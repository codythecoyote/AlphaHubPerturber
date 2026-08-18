"""AlphaGenome loading, model outputs, and biological readouts."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib

import numpy as np


# Rematerialization can move bfloat16 rounding by one or two units.
BFLOAT16_RTOL = 2 ** -6
BFLOAT16_ATOL = 1e-3


@dataclass
class Window:
    """A fixed-length AlphaGenome input window."""

    chrom: str
    start: int
    end: int
    seq: str

    def to_local(self, start, end):
        """Convert genomic coordinates to window-local coordinates."""
        s, e = start - self.start, end - self.start
        if s < 0 or e > len(self.seq):
            raise ValueError(
                f"region {self.chrom}:{start}-{end} lies outside window "
                f"{self.start}-{self.end}. Re-centre or drop this hub."
            )
        return s, e

    def to_local_many(self, regions):
        return [self.to_local(s, e) for s, e in regions]


def fetch_window(fasta, chrom, center, seq_len):
    """Fetch a seq_len window centred on a genomic coordinate."""
    import pyfaidx

    fa = pyfaidx.Fasta(fasta)
    start, end = center - seq_len // 2, center + seq_len // 2
    if start < 0 or end > len(fa[chrom]):
        raise ValueError(f"window {chrom}:{start}-{end} runs off the chromosome")
    seq = str(fa[chrom][start:end]).upper()
    fa.close()
    if len(seq) != seq_len:
        raise ValueError(f"got {len(seq)} bp, expected {seq_len}")
    return Window(chrom=chrom, start=start, end=end, seq=seq)


class AlphaGenomeScorer:
    """Small adapter around the local AlphaGenome research model."""

    RNA = "RNA_SEQ"
    CONTACT = "CONTACT_MAPS"
    TF = "CHIP_TF"

    def __init__(self, cfg, model=None):
        self.cfg = cfg
        self.seq_len = cfg["model"]["seq_len"]
        self.ontology = cfg["model"]["ontology"]
        self.rna_assay = cfg["readout"].get("rna_assay", "total RNA-seq")
        self.eps = cfg["readout"]["eps"]
        self.null = cfg["readout"].get("null", "log")
        self._cache = OrderedDict()
        self._cache_size = 16
        self._gradient_cache = {}
        self._remat_rna_apply = None
        self._remat_score_key = None
        self._printed_shapes = set()
        self._n_calls = 0
        self.model = model if model is not None else self._load_model()
        self._configure_tracks()

    def _load_model(self):
        """Load local weights without initializing unused remote resources."""
        from alphagenome.models import dna_model as public_dna_model
        from alphagenome_research.model import dna_model

        settings = {
            organism: dna_model.OrganismSettings()
            for organism in (
                public_dna_model.Organism.HOMO_SAPIENS,
                public_dna_model.Organism.MUS_MUSCULUS,
            )
        }
        print(f"[model] loading {self.cfg['model']['version']} checkpoint ...")
        model = dna_model.create(
            self.cfg["model"]["checkpoint"], organism_settings=settings
        )
        print(f"[model] device: {model._device_context._device}")  # pylint: disable=protected-access
        return model

    @staticmethod
    def _track_mask(metadata, ontology, assay=None, strand=None):
        """Select tracks by the metadata fields used by this project."""
        mask = metadata["ontology_curie"].astype(str).eq(ontology)
        if assay is not None:
            mask &= metadata["Assay title"].astype(str).str.casefold().eq(
                assay.casefold()
            )
        if strand is not None:
            mask &= metadata["strand"].astype(str).eq(strand)
        return mask.to_numpy()

    @staticmethod
    def _one_index(mask, description):
        indices = np.flatnonzero(mask)
        if len(indices) != 1:
            raise ValueError(
                f"expected exactly one {description} track, found {len(indices)}"
            )
        return int(indices[0])

    def _configure_tracks(self):
        """Resolve GM12878 track indices once from AlphaGenome metadata."""
        from alphagenome.models import dna_model as public_dna_model
        from alphagenome.models import dna_output

        organism_name = self.cfg["model"]["organism"]
        self._organism = public_dna_model.Organism[organism_name]
        metadata = self.model.output_metadata(self._organism)

        rna = metadata.get(dna_output.OutputType.RNA_SEQ)
        rna_indices = {
            strand: self._one_index(
                self._track_mask(rna, self.ontology, self.rna_assay, strand),
                f"{self.ontology} {self.rna_assay} {strand}",
            )
            for strand in ("+", "-")
        }
        self._rna_track_names = {
            strand: str(rna.iloc[index]["name"])
            for strand, index in rna_indices.items()
        }

        contact = metadata.get(dna_output.OutputType.CONTACT_MAPS)
        contact_index = self._one_index(
            self._track_mask(contact, self.ontology),
            f"{self.ontology} contact-map",
        )
        self._contact_track_name = str(contact.iloc[contact_index]["name"])

        tf = metadata.get(dna_output.OutputType.CHIP_TF)
        self._tf_output_indices = np.flatnonzero(
            self._track_mask(tf, self.ontology)
        )
        if len(self._tf_output_indices) != 101:
            raise ValueError(
                f"expected 101 {self.ontology} TF tracks, "
                f"found {len(self._tf_output_indices)}"
            )
        selected_tf = tf.iloc[self._tf_output_indices]
        if selected_tf["transcription_factor"].isna().any():
            raise ValueError("one or more GM12878 TF tracks lack a factor name")
        self.tf_factors = selected_tf["transcription_factor"].astype(str).tolist()
        self.tf_names = selected_tf["name"].astype(str).tolist()
        tf_keys = list(zip(self.tf_names, selected_tf["strand"].astype(str)))
        if len(set(tf_keys)) != len(tf_keys):
            raise ValueError("GM12878 TF track name/strand identities are not unique")

        # Gradients address the padded raw model output, not filtered TrackData.
        raw_rna = self.model._metadata[self._organism].get(  # pylint: disable=protected-access
            dna_output.OutputType.RNA_SEQ
        )
        self._rna_raw_indices = {
            strand: self._one_index(
                self._track_mask(raw_rna, self.ontology, self.rna_assay, strand),
                f"raw {self.ontology} {self.rna_assay} {strand}",
            )
            for strand in ("+", "-")
        }

        print(f"[model] RNA tracks: {list(self._rna_track_names.values())}")
        print(f"[model] contact track: {self._contact_track_name}")
        print(f"[model] TF tracks ({len(self.tf_names)}): {', '.join(self.tf_names)}")
        print(f"[model] TF factors: {len(set(self.tf_factors))} distinct; "
              "repeated labels denote separate assay contexts")

    def _forward(self, seq, modality):
        """Run only the requested output head and return its selected tracks."""
        from alphagenome.models import dna_output

        if len(seq) != self.seq_len:
            raise ValueError(f"sequence has {len(seq)} bp; expected {self.seq_len}")
        output_type = dna_output.OutputType[modality]
        if modality not in self._printed_shapes:
            print(f"[model] compiling first {modality} forward pass ...")
        result = self.model.predict_sequence(
            sequence=seq,
            organism=self._organism,
            requested_outputs=[output_type],
            ontology_terms=[self.ontology],
        )
        track = result.get(output_type)
        if track is None:
            raise ValueError(f"AlphaGenome returned no {modality} output")

        if modality == self.RNA:
            indices = [
                self._one_index(
                    self._track_mask(
                        track.metadata, self.ontology, self.rna_assay, strand
                    ),
                    f"returned {self.ontology} {self.rna_assay} {strand}",
                )
                for strand in ("+", "-")
            ]
            values = np.asarray(track.values[..., indices], dtype=np.float32)
            expected = (self.seq_len, 2)
        elif modality == self.CONTACT:
            index = self._one_index(
                self._track_mask(track.metadata, self.ontology),
                f"returned {self.ontology} contact-map",
            )
            values = np.asarray(
                track.values[..., index], dtype=np.float32
            )
            n = self.seq_len // self.cfg["readout"]["contact_bin"]
            expected = (n, n)
        elif modality == self.TF:
            indices = np.flatnonzero(
                self._track_mask(track.metadata, self.ontology)
            )
            if len(indices) != len(self.tf_names):
                raise ValueError(
                    f"returned {len(indices)} TF tracks; expected {len(self.tf_names)}"
                )
            values = np.asarray(
                track.values[..., indices], dtype=np.float32
            )
            expected = (self.seq_len // 128, len(self.tf_names))
        else:
            raise ValueError(f"unsupported modality: {modality}")

        if values.shape != expected:
            raise ValueError(f"{modality} shape {values.shape}; expected {expected}")
        if not np.isfinite(values).all():
            raise ValueError(f"{modality} contains non-finite predictions")
        if modality not in self._printed_shapes:
            print(f"[model] compiled {modality}: shape={values.shape}")
            self._printed_shapes.add(modality)
        return values

    def predict(self, seq, modality):
        """Return a modality-specific prediction from a small LRU cache."""
        digest = hashlib.sha1(seq.encode()).digest()
        key = (modality, digest)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        value = self._forward(seq, modality)
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        self._n_calls += 1
        if self._n_calls == 1 or self._n_calls % 100 == 0:
            print(f"[model] forward passes: {self._n_calls}")
        return value

    @staticmethod
    def _strand_column(strand):
        if strand not in ("+", "-"):
            raise ValueError(f"gene strand must be '+' or '-', got {strand!r}")
        return 0 if strand == "+" else 1

    def score_expr_raw(self, seq, win, gene):
        """Sum untransformed strand-matched total RNA over the gene body."""
        pred = self.predict(seq, self.RNA)
        s, e = win.to_local(gene["start"], gene["end"])
        strand = self._strand_column(gene["strand"])
        return float(pred[s:e, strand].sum(dtype=np.float64))

    def _transform(self, value, null=None):
        null = null or self.null
        if null == "log":
            return float(np.log2(value + self.eps))
        if null == "linear":
            return float(value)
        raise ValueError(f"unknown null model: {null}")

    def score_expr(self, seq, win, gene):
        return self._transform(self.score_expr_raw(seq, win, gene))

    def score_contact(self, seq, win, region_a, region_b):
        """Mean predicted contact between two genomic regions, on native scale."""
        contact = self.predict(seq, self.CONTACT)
        resolution = self.cfg["readout"]["contact_bin"]
        sa, ea = win.to_local(region_a["start"], region_a["end"])
        sb, eb = win.to_local(region_b["start"], region_b["end"])
        ia = slice(sa // resolution, max((ea - 1) // resolution + 1, sa // resolution + 1))
        ib = slice(sb // resolution, max((eb - 1) // resolution + 1, sb // resolution + 1))
        value = float(contact[ia, ib].mean(dtype=np.float64))
        if not np.isfinite(value):
            raise ValueError("contact score is non-finite")
        return value

    def tf_profile(self, seq, win, region):
        """Return log2 TF ChIP predictions across one unit."""
        pred = self.predict(seq, self.TF)
        s, e = win.to_local(region[0], region[1])
        s, e = s // 128, max((e - 1) // 128 + 1, s // 128 + 1)
        return np.log2(pred[s:e].mean(axis=0) + self.eps)

    def _attribute_grad(self, seq, gene_local, strand):
        """Calculate per-base gradient x input for strand-matched RNA."""
        import jax
        import jax.numpy as jnp
        from alphagenome.models import dna_output
        from alphagenome_research.model import dna_model
        from alphagenome_remat import create_remat_rna_score_apply

        # Ask XLA to prioritize fitting this exact 1 Mb backward graph in memory.
        jax.config.update("jax_memory_fitting_effort", 1.0)
        jax.config.update("jax_memory_fitting_level", "O3")

        cache_key = (hashlib.sha1(seq.encode()).digest(), gene_local, strand)
        if cache_key in self._gradient_cache:
            return self._gradient_cache[cache_key]

        s, e = gene_local
        output_type = dna_output.OutputType.RNA_SEQ
        raw_index = self._rna_raw_indices[strand]

        # The ordinary forward is the reference for the rematerialized graph.
        strand_column = self._strand_column(strand)
        expected_value = self.predict(seq, self.RNA)[
            s:e, strand_column
        ].sum(dtype=np.float64)

        # Build this separate apply once. It uses the same parameters but only
        # traces RNA and rematerializes every memory-heavy architecture block.
        score_key = (gene_local, raw_index)
        if self._remat_rna_apply is None or self._remat_score_key != score_key:
            self._remat_rna_apply, _ = create_remat_rna_score_apply(
                self.model._metadata,  # pylint: disable=protected-access
                gene_local,
                raw_index,
            )
            self._remat_score_key = score_key

        with self.model._device_context as device:  # pylint: disable=protected-access
            x = jax.device_put(
                np.asarray(self.model._one_hot_encoder.encode(seq))[None],  # pylint: disable=protected-access
                device,
            )
            organism_index = jax.device_put(
                np.asarray([dna_model.convert_to_organism_index(self._organism)], dtype=np.int32),
                device,
            )
            negative = jax.device_put(np.asarray([False]), device)
            # The selected score is exposed as one pseudo-track to _predict.
            reindexing = {
                output_type: jax.device_put(
                    np.asarray([0], dtype=np.int32), device
                )
            }

            def objective(params, state, one_hot):
                # Keep track selection and the scalar score inside this graph.
                predictions = dna_model._predict(  # pylint: disable=protected-access
                    params,
                    state,
                    one_hot,
                    organism_index,
                    requested_outputs=(output_type,),
                    negative_strand_mask=negative,
                    strand_reindexing=reindexing,
                    apply_fn=self._remat_rna_apply,
                )
                return predictions[output_type][0, 0, 0].astype(jnp.float32)

            @jax.jit
            def grad_x_input(params, state, one_hot):
                value, gradient = jax.value_and_grad(
                    objective, argnums=2
                )(params, state, one_hot)
                gradient = gradient[0]
                gradient -= gradient.mean(axis=-1, keepdims=True)
                scores = (gradient * one_hot[0]).sum(axis=-1)
                return value, scores

            print(
                "[model] compiling/running block-rematerialized RNA gradient "
                "(O3; often 30-90 min with no intermediate JAX progress) ..."
            )
            value, attribution = jax.device_get(
                grad_x_input(
                    self.model._params,  # pylint: disable=protected-access
                    self.model._state,  # pylint: disable=protected-access
                    x,
                )
            )

        if not np.isclose(
            value,
            expected_value,
            rtol=BFLOAT16_RTOL,
            atol=BFLOAT16_ATOL,
        ):
            raise ValueError(
                "rematerialized RNA score does not match the standard model: "
                f"{float(value):.6g} versus {float(expected_value):.6g}"
            )
        print("[model] rematerialized RNA score matches standard forward")

        attribution = np.asarray(attribution, dtype=np.float32)
        if attribution.shape != (self.seq_len,) or not np.isfinite(attribution).all():
            raise ValueError("gradient attribution has invalid shape or non-finite values")
        self._gradient_cache = {cache_key: attribution}
        print(f"[model] gradient ready: shape={attribution.shape}")
        return attribution

    def attribute(self, seq, win, gene, method="grad"):
        """Return whole-window gradient attribution for the target gene."""
        gene_local = win.to_local(gene["start"], gene["end"])
        if method == "grad":
            return self._attribute_grad(seq, gene_local, gene["strand"])
        raise ValueError(f"unknown attribution method: {method}")

    @property
    def n_forward_calls(self):
        return self._n_calls

    @property
    def cache_entries(self):
        return len(self._cache)
