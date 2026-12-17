// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve {
using ResponseHeaders=std::vector<std::pair<std::string,std::string>>;
inline bool allowed_response_header(std::string_view name) noexcept {
    return name=="Annul-Admission" || name=="Annul-Admission-Placement" || name=="Retry-After";
}
inline void validate_response_header(std::string_view name,std::string_view value) {
    if(!allowed_response_header(name) || value.empty() || value.size()>256)
        throw std::invalid_argument("unsupported or oversized response decision header");
    for(unsigned char byte:value)if(byte<32 || byte>=127)
        throw std::invalid_argument("unsafe response decision header value");
}
inline std::string response_header_wire(const ResponseHeaders & headers) {
    std::string out;
    for(size_t i=0;i<headers.size();++i) {
        const auto & entry=headers[i];validate_response_header(entry.first,entry.second);
        for(size_t j=0;j<i;++j)if(headers[j].first==entry.first)
            throw std::invalid_argument("duplicate response decision header");
        out+=entry.first+": "+entry.second+"\r\n";
    }
    return out;
}
}
