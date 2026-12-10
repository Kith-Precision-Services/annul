// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
// One shared JSON reader; Keel must not depend on Serve to enforce tool schemas.
#include "kps/keel/native_json_wire.hpp"
namespace kps::serve { namespace native_json_wire = kps::keel::native_json_wire; }
