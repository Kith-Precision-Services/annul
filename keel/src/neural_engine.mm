// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#include "kps/keel/neural_engine.hpp"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <initializer_list>
#include <vector>

namespace kps::keel::neural_engine {
namespace {

std::string text_of(NSError* e) {
  return e ? std::string(e.localizedDescription.UTF8String ? e.localizedDescription.UTF8String : "unknown error")
           : std::string("unknown error");
}

// ----- the model file: protocol buffers, only what an ML program with one function needs -----

class Message {
 public:
  Message& num(uint32_t field, uint64_t v) {
    varint((static_cast<uint64_t>(field) << 3u) | 0u);
    varint(v);
    return *this;
  }
  Message& str(uint32_t field, const std::string& s) {
    varint((static_cast<uint64_t>(field) << 3u) | 2u);
    varint(s.size());
    out_ += s;
    return *this;
  }
  Message& msg(uint32_t field, const Message& m) { return str(field, m.out_); }
  // A map entry: key = 1, value = 2.
  Message& entry(uint32_t field, const std::string& key, const Message& value) {
    return msg(field, Message().str(1, key).msg(2, value));
  }
  [[nodiscard]] const std::string& bytes() const noexcept { return out_; }

 private:
  void varint(uint64_t v) {
    while (v >= 0x80u) {
      out_.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
      v >>= 7u;
    }
    out_.push_back(static_cast<char>(v));
  }
  std::string out_;
};

enum MilType : uint32_t { kString = 2, kFloat16 = 10, kInt8 = 21, kInt32 = 23 };

using Shape = std::vector<int64_t>;

Message tensor_type(MilType t, const Shape& shape) {
  Message m;
  m.num(1, t).num(2, shape.size());
  for (int64_t d : shape) m.msg(3, Message().msg(1, Message().num(1, static_cast<uint64_t>(d))));
  return Message().msg(1, m);
}
Message named(const std::string& name, const Message& type) { return Message().str(1, name).msg(2, type); }

Message immediate(MilType t, const Shape& shape, const Message& tensor_value) {
  return Message().msg(2, tensor_type(t, shape)).msg(3, Message().msg(1, tensor_value));
}
Message string_value(const std::string& s) { return immediate(kString, {}, Message().msg(4, Message().str(1, s))); }
Message ints_value(const std::vector<int32_t>& v, bool scalar = false) {
  Message packed;  // proto3 packs repeated ints: one length-delimited run of varints
  std::string run;
  for (int32_t x : v) {
    uint64_t u = static_cast<uint64_t>(static_cast<int64_t>(x));
    while (u >= 0x80u) { run.push_back(static_cast<char>((u & 0x7Fu) | 0x80u)); u >>= 7u; }
    run.push_back(static_cast<char>(u));
  }
  packed.str(1, run);
  return immediate(kInt32, scalar ? Shape{} : Shape{static_cast<int64_t>(v.size())}, Message().msg(2, packed));
}
Message blob_value(MilType t, const Shape& shape, uint64_t offset) {
  return Message().msg(2, tensor_type(t, shape))
      .msg(5, Message().str(1, "@model_path/weights/weight.bin").num(2, offset));
}
Message by_name(const std::string& n) { return Message().msg(1, Message().str(1, n)); }
Message by_value(const Message& v) { return Message().msg(1, Message().msg(2, v)); }

struct Input { std::string key; Message arg; };
Message operation(const std::string& type, std::initializer_list<Input> inputs, const std::string& out, const Message& out_type) {
  Message m;
  m.str(1, type);
  for (const auto& i : inputs) m.entry(2, i.key, i.arg);
  return m.msg(3, named(out, out_type)).entry(5, "name", string_value(out));
}
Message constant(const std::string& name, const Message& type, const Message& value) {
  return Message().str(1, "const").msg(3, named(name, type)).entry(5, "val", value).entry(5, "name", string_value(name));
}

// The weight file: a header, then for each tensor 64 bytes that say what it is, and its bytes, aligned to 64.
class WeightFile {
 public:
  explicit WeightFile(const std::string& path) : f_(path, std::ios::binary) {
    const uint32_t head[16] = {0u, 2u};
    put(head, sizeof(head));
  }
  // Returns the offset a model names it by.
  uint64_t begin(uint32_t blob_type, uint64_t bytes) {
    pad();
    const uint64_t at = pos_;
    struct { uint32_t mark, type; uint64_t size, offset, rest[5]; } meta{0xDEADBEEFu, blob_type, bytes, at + 64u, {}};
    static_assert(sizeof(meta) == 64u);
    put(&meta, sizeof(meta));
    ++count_;
    return at;
  }
  void put(const void* p, size_t n) {
    f_.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
    pos_ += n;
  }
  bool finish() {
    pad();
    f_.seekp(0);
    f_.write(reinterpret_cast<const char*>(&count_), sizeof(count_));
    f_.close();
    return static_cast<bool>(f_);
  }

 private:
  void pad() {
    const char zero[64] = {};
    if (pos_ % 64u) put(zero, 64u - pos_ % 64u);
  }
  std::ofstream f_;
  uint64_t pos_ = 0;
  uint32_t count_ = 0;
};
constexpr uint32_t kBlobFloat16 = 1u, kBlobInt8 = 4u;

bool write_text(NSString* path, const std::string& s) {
  std::ofstream f(path.fileSystemRepresentation, std::ios::binary);
  f << s;
  f.close();
  return static_cast<bool>(f);
}

bool write_package(const ProductSpec& p, const int8_t* q, NSString* root, std::string& err) {
  NSString* model = [root stringByAppendingPathComponent:@"Data/com.apple.CoreML"];
  NSString* weights = [model stringByAppendingPathComponent:@"weights"];
  NSError* e = nil;
  if (![NSFileManager.defaultManager createDirectoryAtPath:weights withIntermediateDirectories:YES attributes:nil error:&e]) {
    err = "Neural Engine: cannot make the model's folder: " + text_of(e);
    return false;
  }
  const int64_t N = p.rows, K = p.cols, T = p.tokens, part = K / p.parts;
  const Message z_type = tensor_type(kFloat16, {1, N, 1, T});
  WeightFile w([weights stringByAppendingPathComponent:@"weight.bin"].fileSystemRepresentation);
  const __fp16 scale = static_cast<__fp16>(p.scale);
  const std::vector<__fp16> scales(static_cast<size_t>(N), scale);
  const uint64_t scale_at = w.begin(kBlobFloat16, scales.size() * 2u);
  w.put(scales.data(), scales.size() * 2u);

  Message block;
  std::string sum;
  block.str(2, "z");
  for (int64_t j = 0; j < p.parts; ++j) {
    const std::string n = std::to_string(j);
    const uint64_t at = w.begin(kBlobInt8, static_cast<uint64_t>(N * part));
    for (int64_t r = 0; r < N; ++r) w.put(q + r * K + j * part, static_cast<size_t>(part));
    const Message w_type = tensor_type(kFloat16, {N, part, 1, 1});
    block.msg(3, operation("constexpr_blockwise_shift_scale",
                           {{"data", by_value(blob_value(kInt8, {N, part, 1, 1}, at))},
                            {"scale", by_value(blob_value(kFloat16, {N, 1, 1, 1}, scale_at))}},
                           "w" + n, w_type));
    const Message four = tensor_type(kInt32, {4}), two = tensor_type(kInt32, {2}), one = tensor_type(kInt32, {});
    block.msg(3, constant("begin" + n, four, ints_value({0, static_cast<int32_t>(j * part), 0, 0})))
        .msg(3, constant("end" + n, four, ints_value({1, static_cast<int32_t>((j + 1) * part), 1, static_cast<int32_t>(T)})))
        .msg(3, operation("slice_by_index", {{"x", by_name("x")}, {"begin", by_name("begin" + n)}, {"end", by_name("end" + n)}},
                          "x" + n, tensor_type(kFloat16, {1, part, 1, T})))
        .msg(3, constant("pad_type" + n, tensor_type(kString, {}), string_value("valid")))
        .msg(3, constant("strides" + n, two, ints_value({1, 1})))
        .msg(3, constant("pad" + n, four, ints_value({0, 0, 0, 0})))
        .msg(3, constant("dilations" + n, two, ints_value({1, 1})))
        .msg(3, constant("groups" + n, one, ints_value({1}, /*scalar=*/true)));
    const bool last = j + 1 == p.parts;
    const std::string y = (p.parts == 1) ? "z" : "y" + n;
    block.msg(3, operation("conv",
                           {{"x", by_name("x" + n)}, {"weight", by_name("w" + n)}, {"pad_type", by_name("pad_type" + n)},
                            {"strides", by_name("strides" + n)}, {"pad", by_name("pad" + n)},
                            {"dilations", by_name("dilations" + n)}, {"groups", by_name("groups" + n)}},
                           y, z_type));
    if (j > 0) {
      const std::string s = last ? "z" : "s" + n;
      block.msg(3, operation("add", {{"x", by_name(sum)}, {"y", by_name(y)}}, s, z_type));
      sum = s;
    } else {
      sum = y;
    }
  }
  const Message function = Message().msg(1, named("x", tensor_type(kFloat16, {1, K, 1, T}))).str(2, "CoreML8").entry(3, "CoreML8", block);
  auto feature = [&](const char* name, int64_t channels) {
    Message array;
    for (int64_t d : {int64_t{1}, channels, int64_t{1}, T}) array.num(1, static_cast<uint64_t>(d));
    array.num(2, 65552u);  // half
    return Message().str(1, name).msg(3, Message().msg(5, array));
  };
  const Message file = Message().num(1, 9)
      .msg(2, Message().msg(1, feature("x", K)).msg(10, feature("z", N)))
      .msg(502, Message().num(1, 1).entry(2, "main", function));
  const char* manifest = R"({"fileFormatVersion":"1.0.0","itemInfoEntries":{
"00000000-0000-4000-8000-000000000001":{"author":"com.apple.CoreML","description":"weights","name":"weights","path":"com.apple.CoreML/weights"},
"00000000-0000-4000-8000-000000000002":{"author":"com.apple.CoreML","description":"model","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"}},
"rootModelIdentifier":"00000000-0000-4000-8000-000000000002"})";
  if (!w.finish() || !write_text([model stringByAppendingPathComponent:@"model.mlmodel"], file.bytes()) ||
      !write_text([root stringByAppendingPathComponent:@"Manifest.json"], manifest)) {
    err = "Neural Engine: cannot write the model file";
    return false;
  }
  return true;
}

}  // namespace

// ----- planes -----

struct Plane::Impl {
  CVPixelBufferRef pixels = nullptr;
  MLMultiArray* array = nil;
  uint16_t* base = nullptr;
  size_t stride = 0, bytes = 0;
  int32_t rows = 0, tokens = 0;
  ~Impl() {
    array = nil;
    if (pixels) {
      CVPixelBufferUnlockBaseAddress(pixels, 0);
      CVPixelBufferRelease(pixels);
    }
  }
};
Plane::Plane(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Plane::~Plane() = default;
uint16_t* Plane::data() const noexcept { return impl_->base; }
size_t Plane::stride() const noexcept { return impl_->stride; }
size_t Plane::size() const noexcept { return impl_->bytes; }
int32_t Plane::rows() const noexcept { return impl_->rows; }
int32_t Plane::tokens() const noexcept { return impl_->tokens; }

std::unique_ptr<Plane> Plane::make(int32_t rows, int32_t tokens, std::string& err) {
  @autoreleasepool {
    auto p = std::make_unique<Impl>();
    NSDictionary* opts = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    if (rows <= 0 || tokens <= 0 ||
        CVPixelBufferCreate(kCFAllocatorDefault, static_cast<size_t>(tokens), static_cast<size_t>(rows),
                            kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)opts, &p->pixels) != kCVReturnSuccess ||
        CVPixelBufferLockBaseAddress(p->pixels, 0) != kCVReturnSuccess) {
      err = "Neural Engine: no shared memory for " + std::to_string(rows) + " x " + std::to_string(tokens);
      return nullptr;
    }
    p->rows = rows;
    p->tokens = tokens;
    p->base = static_cast<uint16_t*>(CVPixelBufferGetBaseAddress(p->pixels));
    p->stride = CVPixelBufferGetBytesPerRow(p->pixels) / 2u;
    const size_t page = static_cast<size_t>(getpagesize());
    // The system maps whole pages, so the last one is ours to its end.
    p->bytes = (p->stride * 2u * static_cast<size_t>(rows) + page - 1u) / page * page;
    p->array = [[MLMultiArray alloc] initWithPixelBuffer:p->pixels shape:@[ @1, @(rows), @1, @(tokens) ]];
    if (reinterpret_cast<uintptr_t>(p->base) % page != 0u || !p->array) {
      err = "Neural Engine: the shared memory does not start on a page";
      return nullptr;
    }
    return std::make_unique<Plane>(std::move(p));
  }
}

// ----- products -----

struct Product::Impl {
  ProductSpec spec;
  MLModel* model = nil;
};
Product::Product(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Product::~Product() = default;
const ProductSpec& Product::spec() const noexcept { return impl_->spec; }

bool available() noexcept {
  if (@available(macOS 15.0, *)) {
    for (id<MLComputeDeviceProtocol> d in MLAllComputeDevices()) {
      if ([(NSObject*)d isKindOfClass:MLNeuralEngineComputeDevice.class]) return true;
    }
  }
  return false;
}

namespace {

// CoreML decides where a model runs, and a kept one may be of other weights or of another system. So
// before a product is trusted, a few of its rows are held against the plain sum.
bool proves_itself(Product& product, const int8_t* q, std::string& err) {
  const ProductSpec& s = product.spec();
  auto x = Plane::make(s.cols, s.tokens, err);
  auto z = Plane::make(s.rows, s.tokens, err);
  if (!x || !z) return false;
  uint32_t seed = 0x9E3779B9u;
  auto* xs = reinterpret_cast<__fp16*>(x->data());
  for (int32_t k = 0; k < s.cols; ++k) {
    for (int32_t t = 0; t < s.tokens; ++t) {
      seed = seed * 1664525u + 1013904223u;
      xs[static_cast<size_t>(k) * x->stride() + static_cast<size_t>(t)] = static_cast<__fp16>(static_cast<float>(seed >> 21u) / 512.0f - 2.0f);
    }
  }
  if (!product.run(*x, *z, err)) return false;
  const auto* zs = reinterpret_cast<const __fp16*>(z->data());
  double off = 0.0, all = 0.0;
  for (int32_t i = 0; i < 16; ++i) {
    const int32_t r = static_cast<int32_t>(static_cast<int64_t>(s.rows - 1) * i / 15), t = static_cast<int32_t>(static_cast<int64_t>(s.tokens - 1) * i / 15);
    double want = 0.0;
    for (int32_t k = 0; k < s.cols; ++k) {
      want += q[static_cast<size_t>(r) * static_cast<size_t>(s.cols) + static_cast<size_t>(k)] *
              static_cast<double>(xs[static_cast<size_t>(k) * x->stride() + static_cast<size_t>(t)]);
    }
    want *= s.scale;
    const double got = zs[static_cast<size_t>(r) * z->stride() + static_cast<size_t>(t)];
    off += (got - want) * (got - want);
    all += want * want;
  }
  if (!(off <= all * 1e-4)) {  // 1% of the signal; a true one stays below 0.4%
    err = "Neural Engine: the product does not give what the matrix gives";
    return false;
  }
  return true;
}

}  // namespace

std::unique_ptr<Product> Product::make(const ProductSpec& spec, const int8_t* q, const std::string& dir,
                                       const std::string& key, std::string& err) {
  if (spec.rows <= 0 || spec.cols <= 0 || spec.tokens <= 0 || spec.parts <= 0 || spec.cols % spec.parts != 0 || !q) {
    err = "Neural Engine: a product needs a matrix whose inputs divide into its parts";
    return nullptr;
  }
  if (!available()) {
    err = "Neural Engine: this machine or system has none to offer";
    return nullptr;
  }
  @autoreleasepool {
    NSFileManager* fm = NSFileManager.defaultManager;
    NSString* folder = @(dir.c_str());
    NSString* kept = [folder stringByAppendingPathComponent:[@(key.c_str()) stringByAppendingString:@".mlmodelc"]];
    NSError* e = nil;
    [fm createDirectoryAtPath:folder withIntermediateDirectories:YES attributes:nil error:nil];
    if (![fm fileExistsAtPath:kept]) {
      NSString* package = [folder stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.%d.mlpackage", key.c_str(), getpid()]];
      [fm removeItemAtPath:package error:nil];
      const bool written = write_package(spec, q, package, err);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      NSURL* compiled = written ? [MLModel compileModelAtURL:[NSURL fileURLWithPath:package] error:&e] : nil;
#pragma clang diagnostic pop
      [fm removeItemAtPath:package error:nil];
      if (!written) return nullptr;
      if (!compiled || (![fm moveItemAtURL:compiled toURL:[NSURL fileURLWithPath:kept] error:&e] && ![fm fileExistsAtPath:kept])) {
        err = "Neural Engine: the model does not compile: " + text_of(e);
        return nullptr;
      }
    }
    MLModelConfiguration* c = [MLModelConfiguration new];
    c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    auto p = std::make_unique<Impl>();
    p->spec = spec;
    p->model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:kept] configuration:c error:&e];
    if (!p->model) {
      err = "Neural Engine: the model does not load: " + text_of(e);
      return nullptr;
    }
    auto product = std::make_unique<Product>(std::move(p));
    return proves_itself(*product, q, err) ? std::move(product) : nullptr;
  }
}

bool Product::run(const Plane& x, Plane& z, std::string& err) {
  const ProductSpec& s = impl_->spec;
  if (x.rows() != s.cols || z.rows() != s.rows || x.tokens() != s.tokens || z.tokens() != s.tokens) {
    err = "Neural Engine: the planes do not fit the product";
    return false;
  }
  @autoreleasepool {
    NSError* e = nil;
    MLDictionaryFeatureProvider* in =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:x.impl_->array]} error:&e];
    MLPredictionOptions* o = [MLPredictionOptions new];
    o.outputBackings = @{@"z" : z.impl_->array};
    id<MLFeatureProvider> out = in ? [impl_->model predictionFromFeatures:in options:o error:&e] : nil;
    if (!out) {
      err = "Neural Engine: the product failed: " + text_of(e);
      return false;
    }
    if ([out featureValueForName:@"z"].multiArrayValue != z.impl_->array) {
      err = "Neural Engine: the result was not written where it was asked for";
      return false;
    }
    return true;
  }
}

}  // namespace kps::keel::neural_engine
