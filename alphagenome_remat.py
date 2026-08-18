"""Memory-bounded AlphaGenome RNA path for exact input gradients."""

import haiku as hk
import jax
import jax.numpy as jnp
import jmp

from alphagenome.models import dna_output
from alphagenome_research.model import attention
from alphagenome_research.model import convolutions
from alphagenome_research.model import embeddings as embeddings_module
from alphagenome_research.model import heads as heads_module
from alphagenome_research.model import layers
from alphagenome_research.model import model as ag_model
from alphagenome_research.model.metadata import metadata as metadata_lib


class RematSequenceEncoder(hk.Module):
    """AlphaGenome encoder with one rematerialization boundary per block."""

    def __call__(self, dna_sequence):
        intermediates = {}

        # Keep the 1 bp embedding, but recompute its internals in backpropagation.
        x = hk.remat(convolutions.DnaEmbedder(name="dna_embedder"))(
            dna_sequence
        )
        intermediates["bin_size_1"] = x
        x = layers.pool(x)

        for block_idx, bin_size in enumerate([2, 4, 8, 16, 32, 64]):
            block = convolutions.DownResBlock(f"downres_block_{block_idx}")
            x = hk.remat(block)(x)
            intermediates[f"bin_size_{bin_size}"] = x
            x = layers.pool(x)
        return x, intermediates


class RematTransformerTower(hk.Module):
    """AlphaGenome transformer with each complete iteration rematerialized."""

    def __call__(self, x):
        pair_x = None
        pair_update_index = 0
        for layer_index in range(9):
            # Match the original construction order and therefore checkpoint names.
            if layer_index % 2 == 0:
                suffix = "" if pair_update_index == 0 else f"_{pair_update_index}"
                pair_update = attention.PairUpdateBlock(
                    name=f"pair_update_block{suffix}"
                )
                pair_update_index += 1
            else:
                pair_update = None
            suffix = "" if layer_index == 0 else f"_{layer_index}"
            bias_block = attention.AttentionBiasBlock(
                name=f"attention_bias_block{suffix}"
            )
            mha_block = attention.MHABlock(name=f"mha_block{suffix}")
            mlp_block = attention.MLPBlock(name=f"mlp_block{suffix}")

            def tower_step(sequence_x, pairwise_x):
                # Bias, attention, and MLP belong in the same boundary. Otherwise
                # the 8192 x 8192 attention intermediates can remain resident.
                if pair_update is not None:
                    pairwise_x = pair_update(sequence_x, pairwise_x)
                attention_bias = bias_block(pairwise_x)
                sequence_x = sequence_x + mha_block(
                    sequence_x, attention_bias
                )
                sequence_x = sequence_x + mlp_block(sequence_x)
                return sequence_x, pairwise_x

            x, pair_x = hk.remat(tower_step)(x, pair_x)
        return x, pair_x


class RematSequenceDecoder(hk.Module):
    """AlphaGenome decoder with one rematerialization boundary per block."""

    def __call__(self, x, intermediates):
        for block_index, bin_size in enumerate([64, 32, 16, 8, 4, 2, 1]):
            suffix = "" if block_index == 0 else f"_{block_index}"
            block = convolutions.UpResBlock(name=f"up_res_block{suffix}")
            x = hk.remat(block)(
                x, intermediates[f"bin_size_{bin_size}"]
            )
        return x


class RematAlphaGenome(ag_model.AlphaGenome):
    """RNA-only AlphaGenome with checkpoint-compatible module names."""

    def __init__(
        self, output_metadata, *, score_region=None, score_track=None, name=None
    ):
        super().__init__(output_metadata, name=name)
        self._score_region = score_region
        self._score_track = score_track

    def __call__(self, dna_sequence, organism_index):
        if set(self._heads) != {heads_module.HeadName.RNA_SEQ}:
            raise ValueError("rematerialized model must contain only the RNA head")
        if (self._score_region is None) != (self._score_track is None):
            raise ValueError("score_region and score_track must be supplied together")

        # Explicit names match the unchanged checkpoint parameter tree.
        trunk, intermediates = RematSequenceEncoder(name="sequence_encoder")(
            dna_sequence
        )
        if self._num_organisms >= 1:
            organism_embedding = hk.Embed(
                self._num_organisms, trunk.shape[-1]
            )(organism_index)
            trunk = trunk + organism_embedding[:, None, :]

        trunk, _ = RematTransformerTower(name="transformer_tower")(trunk)
        decoded = RematSequenceDecoder(name="sequence_decoder")(
            trunk, intermediates
        )

        # The RNA head uses both resolutions. Pair embeddings feed contact only.
        embed_128 = embeddings_module.OutputEmbedder(
            self._num_organisms, name="output_embedder"
        )
        embeddings_128bp = hk.remat(embed_128)(trunk, organism_index)
        embed_1 = embeddings_module.OutputEmbedder(
            self._num_organisms, name="output_embedder_1"
        )
        rna_head = self._heads[heads_module.HeadName.RNA_SEQ]

        def rna_tail(decoded_x, embeddings_128, organism):
            # Fuse these operations so the 3 GiB 1-bp embedding is recomputed,
            # rather than retained as the RNA-head remat input.
            embeddings_1 = embed_1(decoded_x, organism, embeddings_128)
            embeddings = embeddings_module.Embeddings(
                embeddings_1bp=embeddings_1,
                embeddings_128bp=embeddings_128,
                embeddings_pair=None,
            )
            if self._freeze_trunk_embeddings:
                embeddings = jax.tree.map(jax.lax.stop_gradient, embeddings)
            with hk.name_scope("head"):
                predictions = rna_head(embeddings, organism)

            # The production path lets only this scalar cross the remat boundary.
            if self._score_region is not None:
                start, end = self._score_region
                selected = predictions["predictions_1bp"][
                    :, start:end, self._score_track
                ].astype(jnp.bfloat16).astype(jnp.float32)
                score = jnp.sum(selected, axis=1, dtype=jnp.float32)
                return {"predictions_1bp": score[:, None, None]}
            return predictions

        rna_predictions = hk.remat(rna_tail)(
            decoded, embeddings_128bp, organism_index
        )
        return {heads_module.HeadName.RNA_SEQ.value: rna_predictions}, None


def rna_only_metadata(metadata, finite_padding=False):
    """Retain every padded RNA track for both checkpoint organisms."""
    result = {}
    for organism, organism_metadata in metadata.items():
        rna = organism_metadata.get(dna_output.OutputType.RNA_SEQ)
        if finite_padding:
            # Padding rows lack nonzero_mean. Zero prevents unused NaNs from
            # contaminating reverse-mode gradients through the shared head.
            rna = rna.copy()
            padding = rna["name"].astype(str).str.casefold().eq("padding")
            rna.loc[padding, "nonzero_mean"] = 0.0
        result[organism] = metadata_lib.AlphaGenomeOutputMetadata(rna_seq=rna)
    return result


def _create_remat_rna_apply(metadata, score_region=None, score_track=None):
    """Build a rematerialized RNA apply function for existing params/state."""
    metadata = rna_only_metadata(
        metadata, finite_padding=score_region is not None
    )
    # The full-output preflight matches AlphaGenome's policy exactly. The scalar
    # path casts predictions to bfloat16 before summing, then preserves that sum.
    output_dtype = "float32" if score_region is not None else "bfloat16"
    policy = jmp.get_policy(
        f"params=float32,compute=bfloat16,output={output_dtype}"
    )

    @hk.transform_with_state
    def forward(dna_sequence, organism_index):
        with hk.mixed_precision.push_policy(RematAlphaGenome, policy):
            return RematAlphaGenome(
                metadata,
                score_region=score_region,
                score_track=score_track,
            )(dna_sequence, organism_index)

    def apply_fn(params, state, dna_sequence, organism_index):
        (predictions, _), _ = forward.apply(
            params, state, None, dna_sequence, organism_index
        )
        return predictions

    return apply_fn, metadata


def create_remat_rna_apply(metadata):
    """Build the full-RNA version used only by the short equivalence test."""
    return _create_remat_rna_apply(metadata)


def create_remat_rna_score_apply(metadata, gene_local, raw_track_index):
    """Build the scalar gene-body RNA version used by the 1 Mb gradient."""
    return _create_remat_rna_apply(metadata, gene_local, raw_track_index)
