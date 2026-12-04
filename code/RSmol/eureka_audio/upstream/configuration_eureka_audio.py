# coding=utf-8
# Copyright 2026 ERNIE Team and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Eureka-Audio model configuration"""

from typing import Dict, List, Optional
from transformers.configuration_utils import PretrainedConfig


class EurekaAudioConfig(PretrainedConfig):
    """
    Configuration class for Eureka-Audio model.

    This is the configuration class to store the configuration of a [`EurekaAudioForCausalLM`].
    It is used to instantiate a Eureka-Audio model according to the specified arguments.

    Args:
        vocab_size (`int`, *optional*, defaults to 151936):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 2048):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 6144):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 28):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 16):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key_value heads for Grouped Query Attention.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            Maximum sequence length.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer.
        rms_norm_eps (`float`, *optional*, defaults to 1e-6):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `False`):
            Whether to use past key/values attentions.
        rope_theta (`float`, *optional*, defaults to 1000000.0):
            The base period of the RoPE embeddings.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        backbone_config (`dict`, *optional*):
            Configuration for the LLM backbone.
        audio_config (`dict`, *optional*):
            Configuration for audio processing.
        audio_encoder_config (`dict`, *optional*):
            Configuration for the Whisper audio encoder.
        llm_config (`dict`, *optional*):
            Full LLM configuration dict.

    Example:
        ```python
        >>> from transformers import AutoConfig, AutoModelForCausalLM

        >>> config = AutoConfig.from_pretrained("cslys1999/Eureka-Audio-Instruct")
        >>> model = AutoModelForCausalLM.from_pretrained("cslys1999/Eureka-Audio-Instruct")
        ```
    """

    model_type = "eureka_audio"

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = False,
        rope_theta: float = 1000000.0,
        rope_scaling: Optional[Dict] = None,
        attention_dropout: float = 0.0,
        attention_bias: bool = False,
        sliding_window: Optional[int] = None,
        use_sliding_window: bool = False,
        max_window_layers: int = 28,
        # Eureka-Audio specific configs
        backbone_config: Optional[Dict] = None,
        audio_config: Optional[Dict] = None,
        audio_encoder_config: Optional[Dict] = None,
        llm_config: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.sliding_window = sliding_window
        self.use_sliding_window = use_sliding_window
        self.max_window_layers = max_window_layers

        # Eureka-Audio specific configs
        self.backbone_config = backbone_config or {}
        self.audio_config = audio_config or {}
        self.audio_encoder_config = audio_encoder_config or {}
        self.llm_config = llm_config
