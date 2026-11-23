"""
Flux2 Klein Slider Pipeline — text-space interpolation for FLUX.2 Klein 9B.

Subclasses Flux2KleinPipeline to add slider interpolation between a source prompt
and a target (edit) prompt, using the same cross-correspondence-attention approach
as the fibo slider (including src/tgt length branching and field_masked_projection).
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import PIL
import torch

from diffusers import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from .alignment import cross_correspondence_attention, build_allowed_mask_from_two_jsons, build_allowed_mask_with_chat_template


class Flux2AttnProcessorWithKeyScale:
    """Scale the attention keys of each reference image (blending). Keeps flash attention.
    v6: uniform scale for all image tokens (image_key_scale).
    v7: per-image adaptive scale (image_key_scales=[scale_img0, scale_img1]).
    When apply_scaling=False, accepts kwargs but does not scale (passthrough)."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, apply_scaling=True):
        self.apply_scaling = apply_scaling

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        image_key_scale: float = 1.0,
        image_key_scales: list = None,
        num_image_tokens: int = 0,
    ) -> torch.Tensor:
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        # Scale image token keys — reduces attention logits for image columns
        if self.apply_scaling and num_image_tokens > 0:
            img_start = key.shape[1] - num_image_tokens
            if image_key_scales is not None and len(image_key_scales) >= 2:
                # v7: per-image scaling
                tokens_per_image = num_image_tokens // len(image_key_scales)
                key = key.clone()
                for i, s in enumerate(image_key_scales):
                    start = img_start + i * tokens_per_image
                    end = img_start + (i + 1) * tokens_per_image if i < len(image_key_scales) - 1 else key.shape[1]
                    key[:, start:end, :] = key[:, start:end, :] * s
            elif image_key_scale != 1.0:
                # v6: uniform scaling
                key = key.clone()
                key[:, img_start:, :] = key[:, img_start:, :] * image_key_scale

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        else:
            return hidden_states


class Flux2ParallelSelfAttnProcessorWithKeyScale:
    """Scale the attention keys of each reference image (blending). Keeps flash attention.
    When apply_scaling=False, accepts kwargs but does not scale (passthrough)."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, apply_scaling=True):
        self.apply_scaling = apply_scaling

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        image_key_scale: float = 1.0,
        image_key_scales: list = None,
        num_image_tokens: int = 0,
    ) -> torch.Tensor:
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        # Parallel in (QKV + MLP in) projection
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )

        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        # Scale image token keys
        if self.apply_scaling and num_image_tokens > 0:
            img_start = key.shape[1] - num_image_tokens
            if image_key_scales is not None and len(image_key_scales) >= 2:
                # v7: per-image scaling
                tokens_per_image = num_image_tokens // len(image_key_scales)
                key = key.clone()
                for i, s in enumerate(image_key_scales):
                    start = img_start + i * tokens_per_image
                    end = img_start + (i + 1) * tokens_per_image if i < len(image_key_scales) - 1 else key.shape[1]
                    key[:, start:end, :] = key[:, start:end, :] * s
            elif image_key_scale != 1.0:
                # v6: uniform scaling
                key = key.clone()
                key[:, img_start:, :] = key[:, img_start:, :] * image_key_scale

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # Handle the feedforward (FF) logic
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)

        # Concatenate and parallel output projection
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        hidden_states = attn.to_out(hidden_states)

        return hidden_states


class Flux2KleinSliderPipeline(Flux2KleinPipeline):
    """
    Flux2 Klein pipeline extended with text-space slider interpolation.

    Same logic as BriaFiboSliderPipeline:
    - padding mode: tokenize both together with padding="longest" → same length → linear blend
    - all_layers mode: tokenize separately → different lengths → branch on which is longer,
      project the shorter onto the longer via cross_correspondence_attention
    - field_masked_projection: build_allowed_mask_from_two_jsons on chat-template-wrapped text
    """

    def _apply_chat_template(self, text: str) -> str:
        """Wrap prompt text in Qwen3 chat template."""
        messages = [{"role": "user", "content": text}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @staticmethod
    def _get_qwen3_prompt_embeds(
        text_encoder,
        tokenizer,
        prompt,
        dtype=None,
        device=None,
        max_sequence_length: int = 5000,
        hidden_states_layers=(9, 18, 27),
    ):
        """Override base to use padding='longest' instead of padding='max_length'."""
        dtype = text_encoder.dtype if dtype is None else dtype
        device = text_encoder.device if device is None else device

        prompt = [prompt] if isinstance(prompt, str) else prompt

        all_input_ids = []
        all_attention_masks = []

        for single_prompt in prompt:
            messages = [{"role": "user", "content": single_prompt}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=max_sequence_length,
            )
            all_input_ids.append(inputs["input_ids"])
            all_attention_masks.append(inputs["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0).to(device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
        out = out.to(dtype=dtype, device=device)

        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)
        return prompt_embeds

    def _get_qwen3_prompt_embeds_with_slider(
        self,
        prompt: Union[str, List[str]],
        prompt_src: Union[str, List[str]],
        interpolate_alpha: float,
        interpolation_mode: str,
        field_masked_projection: bool,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        max_sequence_length: int = 5000,
        hidden_states_layers: List[int] = (9, 18, 27),
    ) -> torch.Tensor:
        """
        Encode both prompt (target/edit) and prompt_src (source) through Qwen3,
        then interpolate the hidden states at the specified layers.

        Same logic as BriaFiboSliderPipeline.get_prompt_embeds:
        - padding mode: tokenize together → same length → simple blend per layer
        - all_layers mode: tokenize separately → branch on which is longer →
          project shorter onto longer via cross_correspondence_attention
        """
        dtype = dtype or self.text_encoder.dtype
        device = device or self.text_encoder.device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt_src = [prompt_src] if isinstance(prompt_src, str) else prompt_src

        # Apply chat template to both
        prompt_texts = [self._apply_chat_template(p) for p in prompt]
        prompt_src_texts = [self._apply_chat_template(p) for p in prompt_src]

        a = interpolate_alpha
        b = 1.0 - a

        if interpolation_mode == 'padding':
            # Tokenize BOTH together with padding="longest" → same length
            tokenized = self.tokenizer(
                prompt_texts + prompt_src_texts,
                padding="longest",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )
            batch_size = len(prompt)
            input_ids = tokenized.input_ids[:batch_size].to(device)
            attention_mask = tokenized.attention_mask[:batch_size].to(device)
            input_ids_src = tokenized.input_ids[batch_size:].to(device)
            attention_mask_src = tokenized.attention_mask[batch_size:].to(device)

            output_src = self.text_encoder(
                input_ids_src,
                attention_mask=attention_mask_src,
                output_hidden_states=True,
                use_cache=False,
            )
            output_tgt = self.text_encoder(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            # Simple linear blend on all hidden states, then extract the needed layers
            interpolated_layers = []
            for layer_idx in hidden_states_layers:
                hs_tgt = output_tgt.hidden_states[layer_idx]
                hs_src = output_src.hidden_states[layer_idx]
                interpolated_layers.append(a * hs_tgt + b * hs_src)

        elif interpolation_mode == 'all_layers':
            # Tokenize SEPARATELY with padding="longest" (each batch=1, so no padding)
            tokenized_tgt = self.tokenizer(
                prompt_texts,
                padding="longest",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )
            tokenized_src = self.tokenizer(
                prompt_src_texts,
                padding="longest",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )

            input_ids = tokenized_tgt.input_ids.to(device)
            attention_mask = tokenized_tgt.attention_mask.to(device)
            input_ids_src = tokenized_src.input_ids.to(device)
            attention_mask_src = tokenized_src.attention_mask.to(device)

            output_tgt = self.text_encoder(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            output_src = self.text_encoder(
                input_ids_src,
                attention_mask=attention_mask_src,
                output_hidden_states=True,
                use_cache=False,
            )

            # Branch based on which sequence is longer (same logic as fibo)
            if input_ids_src.shape[-1] <= input_ids.shape[-1]:
                # src is shorter or equal → project src onto tgt

                allowed_mask = None
                if field_masked_projection:
                    allowed_mask, _ = build_allowed_mask_with_chat_template(
                        tokenizer=self.tokenizer,
                        src_json_raw=prompt_src[0],
                        tgt_json_raw=prompt[0],
                        src_text_wrapped=prompt_src_texts[0],
                        tgt_text_wrapped=prompt_texts[0],
                        device=device,
                    )

                interpolated_layers = []
                for layer_idx in hidden_states_layers:
                    hs_tgt = output_tgt.hidden_states[layer_idx]
                    hs_src = output_src.hidden_states[layer_idx]

                    A, _ = cross_correspondence_attention(
                        src=hs_src,
                        tgt=hs_tgt,
                        src_mask=attention_mask_src,
                        tgt_mask=attention_mask,
                        temperature=0.05,
                        use_cosine=True,
                        pos_sigma=10.0,
                        pos_beta=1.0,
                        topk=1,
                        allowed_mask=allowed_mask if field_masked_projection else None,
                    )
                    aligned_src = torch.matmul(A, hs_src)
                    interpolated_layers.append(a * hs_tgt + b * aligned_src)

            else:
                # tgt is shorter → project tgt onto src

                allowed_mask = None
                if field_masked_projection:
                    allowed_mask, _ = build_allowed_mask_with_chat_template(
                        tokenizer=self.tokenizer,
                        src_json_raw=prompt[0],
                        tgt_json_raw=prompt_src[0],
                        src_text_wrapped=prompt_texts[0],
                        tgt_text_wrapped=prompt_src_texts[0],
                        device=device,
                    )

                interpolated_layers = []
                for layer_idx in hidden_states_layers:
                    hs_tgt = output_tgt.hidden_states[layer_idx]
                    hs_src = output_src.hidden_states[layer_idx]

                    A, _ = cross_correspondence_attention(
                        src=hs_tgt,
                        tgt=hs_src,
                        src_mask=attention_mask,
                        tgt_mask=attention_mask_src,
                        temperature=0.05,
                        use_cosine=True,
                        pos_sigma=10.0,
                        pos_beta=1.0,
                        topk=1,
                        allowed_mask=allowed_mask if field_masked_projection else None,
                    )
                    aligned_tgt = torch.matmul(A, hs_tgt)
                    interpolated_layers.append(a * aligned_tgt + b * hs_src)

        elif interpolation_mode == 'joint_layers':
            # Tokenize SEPARATELY (same as all_layers)
            tokenized_tgt = self.tokenizer(
                prompt_texts,
                padding="longest",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )
            tokenized_src = self.tokenizer(
                prompt_src_texts,
                padding="longest",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )

            input_ids = tokenized_tgt.input_ids.to(device)
            attention_mask = tokenized_tgt.attention_mask.to(device)
            input_ids_src = tokenized_src.input_ids.to(device)
            attention_mask_src = tokenized_src.attention_mask.to(device)

            output_tgt = self.text_encoder(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            output_src = self.text_encoder(
                input_ids_src,
                attention_mask=attention_mask_src,
                output_hidden_states=True,
                use_cache=False,
            )

            # Stack layers into single fat embedding: [B, seq_len, 3*D]
            src_stacked = torch.cat([output_src.hidden_states[k] for k in hidden_states_layers], dim=-1)
            tgt_stacked = torch.cat([output_tgt.hidden_states[k] for k in hidden_states_layers], dim=-1)

            if input_ids_src.shape[-1] <= input_ids.shape[-1]:
                # src is shorter or equal → project src onto tgt

                allowed_mask = None
                if field_masked_projection:
                    allowed_mask, _ = build_allowed_mask_with_chat_template(
                        tokenizer=self.tokenizer,
                        src_json_raw=prompt_src[0],
                        tgt_json_raw=prompt[0],
                        src_text_wrapped=prompt_src_texts[0],
                        tgt_text_wrapped=prompt_texts[0],
                        device=device,
                    )

                A, _ = cross_correspondence_attention(
                    src=src_stacked,
                    tgt=tgt_stacked,
                    src_mask=attention_mask_src,
                    tgt_mask=attention_mask,
                    temperature=0.05,
                    use_cosine=True,
                    pos_sigma=10.0,
                    pos_beta=1.0,
                    topk=1,
                    allowed_mask=allowed_mask if field_masked_projection else None,
                )
                aligned_src = torch.matmul(A, src_stacked)
                prompt_embeds = a * tgt_stacked + b * aligned_src

            else:
                # tgt is shorter → project tgt onto src

                allowed_mask = None
                if field_masked_projection:
                    allowed_mask, _ = build_allowed_mask_with_chat_template(
                        tokenizer=self.tokenizer,
                        src_json_raw=prompt[0],
                        tgt_json_raw=prompt_src[0],
                        src_text_wrapped=prompt_texts[0],
                        tgt_text_wrapped=prompt_src_texts[0],
                        device=device,
                    )

                A, _ = cross_correspondence_attention(
                    src=tgt_stacked,
                    tgt=src_stacked,
                    src_mask=attention_mask,
                    tgt_mask=attention_mask_src,
                    temperature=0.05,
                    use_cosine=True,
                    pos_sigma=10.0,
                    pos_beta=1.0,
                    topk=1,
                    allowed_mask=allowed_mask if field_masked_projection else None,
                )
                aligned_tgt = torch.matmul(A, tgt_stacked)
                prompt_embeds = a * aligned_tgt + b * src_stacked

            # Already [B, seq_len, 3*D=12288] — return directly
            prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
            return prompt_embeds

        else:
            raise ValueError(f"Unknown interpolation_mode: {interpolation_mode}")

        # Stack and reshape to (B, seq_len, num_layers * hidden_dim)
        out = torch.stack(interpolated_layers, dim=1)  # [B, num_layers, seq_len, D]
        out = out.to(dtype=dtype, device=device)

        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

        return prompt_embeds

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        prompt_src: Optional[Union[str, List[str]]] = None,
        interpolate_alpha: float = 1.0,
        interpolation_mode: str = "padding",
        field_masked_projection: bool = False,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 5000,
        text_encoder_out_layers: Tuple[int] = (9, 18, 27),
    ):
        """
        Override encode_prompt to support slider interpolation.

        When prompt_src is provided, uses slider interpolation between
        prompt_src and prompt at the given alpha.
        """
        device = device or self._execution_device

        if prompt is None:
            prompt = ""

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            if prompt_src is not None:
                prompt_embeds = self._get_qwen3_prompt_embeds_with_slider(
                    prompt=prompt,
                    prompt_src=prompt_src,
                    interpolate_alpha=interpolate_alpha,
                    interpolation_mode=interpolation_mode,
                    field_masked_projection=field_masked_projection,
                    device=device,
                    max_sequence_length=max_sequence_length,
                    hidden_states_layers=list(text_encoder_out_layers),
                )
            else:
                prompt_embeds = self._get_qwen3_prompt_embeds(
                    text_encoder=self.text_encoder,
                    tokenizer=self.tokenizer,
                    prompt=prompt,
                    device=device,
                    max_sequence_length=max_sequence_length,
                    hidden_states_layers=list(text_encoder_out_layers),
                )

        batch_size, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        text_ids = self._prepare_text_ids(prompt_embeds)
        text_ids = text_ids.to(device)
        return prompt_embeds, text_ids

    @torch.no_grad()
    def __call__(
        self,
        image: Optional[Union[List[PIL.Image.Image], PIL.Image.Image]] = None,
        prompt: Union[str, List[str]] = None,
        prompt_src: Optional[Union[str, List[str]]] = None,
        interpolate_alpha: float = 1.0,
        interpolation_mode: str = "padding",
        field_masked_projection: bool = False,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        sigmas: Optional[List[float]] = None,
        guidance_scale: float = 4.0,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[Union[str, List[str]]] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 5000,
        text_encoder_out_layers: Tuple[int] = (9, 18, 27),
        image_key_scales: Optional[List[float]] = None,
    ):
        """
        Override __call__ to add slider parameters.

        Only the positive prompt gets slider interpolation; the negative prompt
        (empty string for CFG) is encoded normally via the parent class.

        image_key_scales: Optional per-image key scales, e.g. [scale_img0, scale_img1], used for
        blending: each reference image's attention keys are scaled by its weight.
        """
        import numpy as np

        # 1. Check inputs
        self.check_inputs(
            prompt=prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            guidance_scale=guidance_scale,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # 3. Prepare text embeddings — with slider interpolation for positive prompt
        prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            prompt_src=prompt_src,
            interpolate_alpha=interpolate_alpha,
            interpolation_mode=interpolation_mode,
            field_masked_projection=field_masked_projection,
            prompt_embeds=prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )

        if self.do_classifier_free_guidance:
            negative_prompt = ""
            if prompt is not None and isinstance(prompt, list):
                negative_prompt = [negative_prompt] * len(prompt)
            # Negative prompt encoded normally (no slider)
            negative_prompt_embeds, negative_text_ids = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                text_encoder_out_layers=text_encoder_out_layers,
            )

        # 4. Process images
        if image is not None and not isinstance(image, list):
            image = [image]

        condition_images = None
        if image is not None:
            for img in image:
                self.image_processor.check_image_input(img)

            condition_images = []
            for img in image:
                image_width, image_height = img.size
                if image_width * image_height > 1024 * 1024:
                    img = self.image_processor._resize_to_target_area(img, 1024 * 1024)
                    image_width, image_height = img.size

                multiple_of = self.vae_scale_factor * 2
                image_width = (image_width // multiple_of) * multiple_of
                image_height = (image_height // multiple_of) * multiple_of
                img = self.image_processor.preprocess(img, height=image_height, width=image_width, resize_mode="crop")
                condition_images.append(img)
                height = height or image_height
                width = width or image_width

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 5. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, latent_ids = self.prepare_latents(
            batch_size=batch_size * num_images_per_prompt,
            num_latents_channels=num_channels_latents,
            height=height,
            width=width,
            dtype=prompt_embeds.dtype,
            device=device,
            generator=generator,
            latents=latents,
        )

        image_latents = None
        image_latent_ids = None
        if condition_images is not None:
            image_latents, image_latent_ids = self.prepare_image_latents(
                images=condition_images,
                batch_size=batch_size * num_images_per_prompt,
                generator=generator,
                device=device,
                dtype=self.vae.dtype,
            )

        # 6. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        if hasattr(self.scheduler.config, "use_flow_sigmas") and self.scheduler.config.use_flow_sigmas:
            sigmas = None
        image_seq_len = latents.shape[1]
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # 7. Per-image key scaling (blending)
        _original_processors = None
        num_image_tokens = image_latents.shape[1] if image_latents is not None else 0
        if num_image_tokens > 0 and image_key_scales is not None:
            from diffusers.models.transformers.transformer_flux2 import Flux2Attention, Flux2ParallelSelfAttention
            _original_processors = {}
            for name, module in self.transformer.named_modules():
                if isinstance(module, Flux2Attention):
                    _original_processors[name] = module.processor
                    module.set_processor(Flux2AttnProcessorWithKeyScale())
                elif isinstance(module, Flux2ParallelSelfAttention):
                    _original_processors[name] = module.processor
                    module.set_processor(Flux2ParallelSelfAttnProcessorWithKeyScale())
            attention_kwargs = dict(attention_kwargs or {})
            attention_kwargs.update({"image_key_scales": image_key_scales, "num_image_tokens": num_image_tokens})
            self._attention_kwargs = attention_kwargs

        # 8. Denoising loop
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                latent_model_input = latents.to(self.transformer.dtype)
                latent_image_ids = latent_ids

                if image_latents is not None:
                    latent_model_input_with_img = torch.cat([latents, image_latents], dim=1).to(self.transformer.dtype)
                    latent_image_ids_with_img = torch.cat([latent_ids, image_latent_ids], dim=1)
                else:
                    latent_model_input_with_img = None

                cond_input = latent_model_input_with_img if latent_model_input_with_img is not None else latent_model_input
                cond_ids = latent_image_ids_with_img if latent_model_input_with_img is not None else latent_image_ids

                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=cond_input,
                        timestep=timestep / 1000,
                        guidance=torch.tensor([guidance_scale], device=device),
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=cond_ids,
                        joint_attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                    )[0]
                noise_pred = noise_pred[:, : latents.size(1) :]

                if self.do_classifier_free_guidance:
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=cond_input,
                            timestep=timestep / 1000,
                            guidance=torch.tensor([guidance_scale], device=device),
                            encoder_hidden_states=negative_prompt_embeds,
                            txt_ids=negative_text_ids,
                            img_ids=cond_ids,
                            joint_attention_kwargs=self._attention_kwargs,
                            return_dict=False,
                        )[0]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1) :]
                    noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        self._current_timestep = None

        # Restore original attention processors
        if _original_processors is not None:
            from diffusers.models.transformers.transformer_flux2 import Flux2Attention, Flux2ParallelSelfAttention
            for name, module in self.transformer.named_modules():
                if name in _original_processors:
                    module.set_processor(_original_processors[name])

        latents = self._unpack_latents_with_ids(latents, latent_ids)

        latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(
            latents.device, latents.dtype
        )
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self._unpatchify_latents(latents)
        if output_type == "latent":
            image = latents
        else:
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        from diffusers.pipelines.flux2.pipeline_output import Flux2PipelineOutput
        return Flux2PipelineOutput(images=image)
