"""Reuse sealed pairing evidence and the established source-specific Mizar rules."""
from __future__ import annotations

from collections import Counter
from itertools import zip_longest
import importlib.util
from pathlib import Path, PurePosixPath
import re

from mizar_s3_data_prepare.io_utils import digest, identity, iter_rows
from mizar_s3_data_prepare.mapping import AVQAMapper, AudioMCQMapper, Unmatched, candidate_mcq_key, slash
from mizar_s3_data_prepare.prepare import verify_dataset as verify_s3
from .schema import pairing_digest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class SealedS3:
    def __init__(self, root):
        self.entries, self.inputs = {}, {}
        if root is None or not Path(root).exists():
            return
        root = Path(root).resolve(strict=True)
        seal = verify_s3(root, check_audio=False)
        self.inputs["sealed_s3_manifest"] = identity(root / "manifest.json")
        for name in seal["files"]:
            self.inputs["sealed_s3_" + name] = identity(root / name)
        for row, selected in zip_longest(iter_rows(root / "train.json"), iter_rows(root / "selection.jsonl")):
            if row is None or selected is None or selected.get("status") != "verified":
                raise ValueError("invalid sealed S3 selection")
            evidence = selected.get("evidence")
            if not isinstance(evidence, dict):
                raise ValueError("sealed S3 is missing its recording pairing evidence")
            self.entries[row["sample_key"]] = {
                "pairing_digest": pairing_digest(row), "resolved_path": selected["resolved_path"],
                "original_reference": row["filepath1"], "evidence": evidence,
                "s3_source_record_sha256": selected["source_record_sha256"],
                "s3_selection_sha256": digest(selected), "s3_seal_sha256": seal["seal_sha256"]}

    def get(self, row):
        entry = self.entries.get(row["sample_key"])
        if entry is not None and entry["pairing_digest"] != pairing_digest(row):
            raise Unmatched("sealed_s3_and_s2_sample_pairing_conflict")
        if entry is not None and row["source"] == "avqa":
            # The old exact20 identity connects S2 chunk provenance to the S3
            # raw recording reference; it is NOT checked against today's audio.
            if PurePosixPath(slash(entry["original_reference"])).stem != row["audio_identity"].split(":")[-1]:
                raise Unmatched("sealed_s3_avqa_reference_disagrees_with_s2_historical_identity")
        return entry


def s2_raw_reference(row):
    """Translate only explicit, documented source roots; never search globally."""
    value = slash(row["filepath1"])
    path = PurePosixPath(value)
    if ".." in path.parts:
        raise Unmatched("unsafe_s2_original_audio_reference")
    source = row["source_dataset"]
    prefixes = {"AudioCaps": "audiocaps_audios/", "Clotho": "clotho_audios/",
                "CompA-R": "compa_r_audios/", "TACOS": "tacos_audios/",
                "MusicCaps": "musiccaps_audios/"}
    if source in prefixes:
        return prefixes[source] + path.name
    if source == "LP-MusicCaps-MTT":
        marker = "/MagnaTagATune/extracted/"
        if value.count(marker) != 1:
            raise Unmatched("unrecognized_s2_magnatagatune_original_root")
        return "magnatagatune_audios/" + value.split(marker, 1)[1]
    if source == "SpeechCraft":
        match = re.search(r"/(train-clean-100|train-clean-360|train-other-500)/(.+)$", value)
        if not match:
            raise Unmatched("s2_speechcraft_split_missing")
        return "libritts_r_audios/" + match[1] + "/" + match[2]
    raise Unmatched("unregistered_s2_original_reference_source")


class SourceRules:
    def __init__(self, config):
        spec = importlib.util.spec_from_file_location("samsone_s2_mizar_audio_rules", SCRIPTS / "audit_mizar_s1_raw_audio.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.config = Path(config)
        self.rules = self.module.load_rules(self.config)
        self.built, self.inputs, self.used = set(), {}, {}

    def resolve(self, raw):
        if raw in self.used:
            result = self.used[raw]
            if result["status"] != "exists":
                raise Unmatched("source_rule_" + result["status"], result)
            return result["path"], {"method": "established_mizar_source_rule", "raw_path": raw, "resolution": result}
        candidates = [r for r in self.rules if r["field"] == "audio_path" and raw.startswith(r["prefix"])]
        if not candidates:
            raise Unmatched("source_mapping_rule_missing", {"raw_path": raw})
        for rule in candidates:
            if rule["name"] in self.built:
                continue
            assets = []
            if rule["match"] == "audiocaps_v2":
                assets = [rule["metadata_root"] / (split + ".csv") for split in ("train", "val", "test")]
            elif rule["match"] == "s2_mapping":
                assets = [rule["s2_mapping_jsonl"]]
            for asset in assets:
                self.inputs[str(asset)] = identity(asset)
            roots = [*rule["roots"], *rule.get("flat_roots", [])]
            if not any(root.is_dir() for root in roots):
                raise FileNotFoundError(f"none of the configured source roots are mounted: {roots}")
            self.module.build_recursive_indexes([rule], progress=True)
            self.built.add(rule["name"])
        result = self.module.resolve(raw, "audio_path", candidates)
        self.used[raw] = result
        if result["status"] != "exists":
            raise Unmatched("source_rule_" + result["status"], result)
        path = Path(result["path"]).resolve(strict=True)
        allowed = [root.resolve() for rule in candidates for root in (*rule["roots"], *rule.get("flat_roots", []))]
        if not any(path.is_relative_to(root) for root in allowed):
            raise Unmatched("source_mapping_path_escapes_configured_roots", {"resolved_path": str(path)})
        result["path"] = str(path)
        return str(path), {"method": "established_mizar_source_rule", "raw_path": raw, "resolution": result}

    def recheck(self):
        for record in self.inputs.values():
            if identity(record["path"]) != record:
                raise ValueError("source mapping metadata changed during preparation")
        if not self.used:
            return
        fresh = SourceRules(self.config)
        for raw, previous in self.used.items():
            try:
                fresh.resolve(raw)
            except Unmatched:
                pass
            if fresh.used.get(raw) != previous:
                raise ValueError(f"source mapping candidates changed during audit: {raw}")


class Mappers:
    def __init__(self, avqa_metadata, avqa_root, history, audit, needed_keys, s3_dataset, mapping_json):
        self.sealed = SealedS3(s3_dataset)
        self.avqa = AVQAMapper(avqa_metadata, avqa_root)
        self.history = AudioMCQMapper(history, audit, needed_keys)
        self.rules = SourceRules(mapping_json)
        self.errors, self.methods = {}, Counter()

    def proxy(self, row, cached):
        return dict(row, filepath1=cached["original_reference"] if cached else row["filepath1"])

    def observe(self, row):
        try:
            cached = self.sealed.get(row)
            if row["source"] == "avqa":
                self.avqa.observe(self.proxy(row, cached))
        except Unmatched as error:
            self.errors[row["sample_key"]] = error

    def resolve(self, row):
        if row["sample_key"] in self.errors:
            raise self.errors[row["sample_key"]]
        cached = self.sealed.get(row)
        if row["source"] == "avqa":
            path, evidence = self.avqa.resolve(self.proxy(row, cached))
            if cached:
                if evidence["recording_id"] != cached["evidence"].get("recording_id"):
                    raise Unmatched("sealed_s3_and_current_avqa_recording_conflict")
                evidence = dict(evidence, sealed_s3=cached)
            return path, evidence
        entries = self.history.entries.get(candidate_mcq_key(row), {})
        if len(entries) > 1:
            raise Unmatched("audiomcq_conflicting_historical_raw_references", {"paths": sorted(entries)})
        historical = None
        try:
            historical = self.history.resolve(row)
            path, evidence = historical
            evidence = dict(evidence)
            evidence["historical_gold_matches_s2"] = evidence.pop("historical_gold_matches_s3")
            evidence["gold_authority"] = "unchanged_s2_metadata"
            historical = path, evidence
        except Unmatched as error:
            if error.reason not in {"audiomcq_no_historical_strong_direct_identity_options",
                                    "audiomcq_historical_audit_missing", "audiomcq_historical_audit_not_successful"}:
                raise
        if cached:
            if (historical and Path(historical[0]) != Path(cached["resolved_path"])
                    and Path(historical[0]).resolve() != Path(cached["resolved_path"]).resolve()):
                raise Unmatched("sealed_s3_and_historical_audio_path_conflict")
            return cached["resolved_path"], {"method": "sealed_s3_identity_checked_against_s2", "sealed_s3": cached}
        if historical:
            # A previously successful but now missing/empty file is explicitly
            # excluded by the auditor, never silently replaced by another copy.
            return historical
        raw = next(iter(entries)) if entries else s2_raw_reference(row)
        path, evidence = self.rules.resolve(raw)
        return path, dict(evidence, s2_declared_original_reference=row["filepath1"],
                          historical_identity_present=bool(entries), gold_authority="unchanged_s2_metadata")
