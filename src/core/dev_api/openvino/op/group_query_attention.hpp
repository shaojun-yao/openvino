// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <string>
#include <vector>

#include "openvino/op/op.hpp"

namespace ov::op::internal {

enum class GroupQueryAttentionInputs : int64_t {
    QUERY = 0,                  // Q (mandatory)
    KEY = 1,                    // K (mandatory)
    VALUE = 2,                  // V (mandatory)
    PAST_KEY = 3,               // KV cache key (mandatory)
    PAST_VALUE = 4,             // KV cache value (mandatory)
    SEQLENS_K = 5,              // Sequence lengths (mandatory)
    TOTAL_SEQUENCE_LENGTH = 6,  // Total sequence length (mandatory)
    COS_CACHE = 7,              // RoPE cos cache (optional, required if do_rotary=1)
    SIN_CACHE = 8,              // RoPE sin cache (optional, required if do_rotary=1)
    POSITION_IDS = 9,           // Position IDs (optional)
    ATTENTION_MASK = 10,        // Attention mask (optional)
    HEAD_SINK = 11,             // head_sink (reserved, not supported)
    K_SCALE = 12,               // Quantization scale for K (optional, required if kv_cache_bit_width != 0)
    V_SCALE = 13,               // Quantization scale for V (optional, required if kv_cache_bit_width != 0)
};

// This is an experimental operation that is implemented in the plugins.
class OPENVINO_API GroupQueryAttention : public Op {
public:
    OPENVINO_OP("GroupQueryAttention");

    GroupQueryAttention() = default;
    GroupQueryAttention(const ov::OutputVector& args,
                        int64_t num_heads,
                        int64_t kv_num_heads,
                        float scale,
                        bool do_rotary,
                        bool rotary_interleaved,
                        int64_t kv_cache_bit_width = 0,
                        const std::string& k_quant_type = "NONE",
                        const std::string& v_quant_type = "NONE");
    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    int64_t get_num_heads() const {
        return m_num_heads;
    }
    int64_t get_kv_num_heads() const {
        return m_kv_num_heads;
    }
    float get_scale() const {
        return m_scale;
    }
    bool get_do_rotary() const {
        return m_do_rotary;
    }
    bool get_rotary_interleaved() const {
        return m_rotary_interleaved;
    }
    int64_t get_kv_cache_bit_width() const {
        return m_kv_cache_bit_width;
    }
    const std::string& get_k_quant_type() const {
        return m_k_quant_type;
    }
    const std::string& get_v_quant_type() const {
        return m_v_quant_type;
    }
    // KV cache is quantized when a bit width is set and a K quantization scheme is selected.
    bool is_kv_quantized() const {
        return m_kv_cache_bit_width != 0 && m_k_quant_type != "NONE";
    }

    bool has_input(int64_t input_position) const;

private:
    int64_t m_num_heads = 0;
    int64_t m_kv_num_heads = 0;
    float m_scale = 0;
    bool m_do_rotary = false;
    bool m_rotary_interleaved = false;
    int64_t m_kv_cache_bit_width = 0;
    std::string m_k_quant_type = "NONE";
    std::string m_v_quant_type = "NONE";
};

}  // namespace ov::op::internal
