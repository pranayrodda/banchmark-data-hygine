from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..synthetic_data.data_dictionary import read_worksheet_rows
from ..synthetic_data.generator import GeneratedDataset


def normalize_reference_key(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _column_indexes(
    sheet_name: str,
    rows: list[list[str]],
    required_headers: tuple[str, ...],
) -> dict[str, int]:
    if not rows:
        raise ValueError(f"MasterList sheet {sheet_name!r} is empty.")
    header_indexes = {
        normalize_reference_key(header): index
        for index, header in enumerate(rows[0])
        if header
    }
    missing = [
        header
        for header in required_headers
        if normalize_reference_key(header) not in header_indexes
    ]
    if missing:
        raise ValueError(
            f"MasterList sheet {sheet_name!r} is missing columns: {missing}"
        )
    return header_indexes


def _records(
    path: Path,
    sheet_name: str,
    required_headers: tuple[str, ...],
) -> list[dict[str, str]]:
    rows = read_worksheet_rows(path, sheet_name)
    indexes = _column_indexes(sheet_name, rows, required_headers)
    return [
        {
            header: row[indexes[normalize_reference_key(header)]]
            if indexes[normalize_reference_key(header)] < len(row)
            else ""
            for header in required_headers
        }
        for row in rows[1:]
        if any(value.strip() for value in row)
    ]


def _add_lookup(
    lookup: dict[str, set[str]],
    source: str,
    canonical: str | None = None,
) -> None:
    if not source.strip():
        return
    target = canonical if canonical is not None else source
    if target.strip():
        lookup.setdefault(normalize_reference_key(source), set()).add(target.strip())


@dataclass(frozen=True)
class MasterListReference:
    benchmark_names: dict[str, set[str]]
    benchmark_categories: dict[str, set[str]]
    instance_types: dict[str, set[str]]
    instance_type_aliases: dict[str, set[str]]
    instance_type_alias_issues: dict[str, set[str]]
    cloud_providers: dict[str, set[str]]
    sut_types: dict[str, set[str]]
    cpu_models: dict[str, set[str]]
    processor_families: dict[str, set[str]]
    processor_vendors: dict[str, set[str]]
    server_manufacturers: dict[str, set[str]]
    server_models: dict[str, set[str]]
    bios_enums: dict[str, tuple[str, dict[str, set[str]]]]
    reference_issues: list[dict[str, Any]]


def load_masterlist(path: Path) -> MasterListReference:
    """Load canonical values without modifying or rewriting the supplied workbook."""
    benchmark_names: dict[str, set[str]] = {}
    benchmark_categories: dict[str, set[str]] = {}
    for row in _records(
        path,
        "Benchmark",
        ("benchmarkType", "benchmarkCategory"),
    ):
        name = row["benchmarkType"].strip()
        category = row["benchmarkCategory"].strip()
        _add_lookup(benchmark_names, name)
        if name and category:
            _add_lookup(benchmark_categories, name, category)

    instance_types: dict[str, set[str]] = {}
    cloud_providers: dict[str, set[str]] = {}
    for row in _records(
        path,
        "instanceType",
        ("instanceType", "CPUModel", "CloudProvider", "Family"),
    ):
        _add_lookup(instance_types, row["instanceType"])
        _add_lookup(cloud_providers, row["CloudProvider"])

    sut_types: dict[str, set[str]] = {}
    for row in _records(path, "sutType", ("sutType",)):
        _add_lookup(sut_types, row["sutType"])

    cpu_models: dict[str, set[str]] = {}
    processor_families: dict[str, set[str]] = {}
    processor_vendors: dict[str, set[str]] = {}
    for row in _records(
        path,
        "CPUModel",
        ("CPUModel", "Family", "Model", "CPUManufacturer"),
    ):
        _add_lookup(cpu_models, row["CPUModel"])
        _add_lookup(cpu_models, row["Model"])
        _add_lookup(processor_families, row["Family"])
        _add_lookup(processor_vendors, row["CPUManufacturer"])

    server_manufacturers: dict[str, set[str]] = {}
    server_models: dict[str, set[str]] = {}
    for row in _records(path, "ServerOEM", ("Manufacturer", "Model")):
        _add_lookup(server_manufacturers, row["Manufacturer"])
        _add_lookup(server_models, row["Model"])

    bios_enums: dict[str, tuple[str, dict[str, set[str]]]] = {}
    for row in _records(path, "ENUMs", ("Fields", "ENUM")):
        field_name = row["Fields"].strip()
        if not field_name:
            continue
        values: dict[str, set[str]] = {}
        for allowed_value in row["ENUM"].split(","):
            _add_lookup(values, allowed_value.strip())
        key = normalize_reference_key(field_name)
        existing = bios_enums.get(key)
        if existing is None:
            bios_enums[key] = (field_name, values)
        else:
            existing[1].update(values)

    alias_values: dict[str, set[str]] = {}
    alias_issues: dict[str, set[str]] = {}
    alias_pair_counts: Counter[tuple[str, str]] = Counter()
    raw_alias_targets: dict[str, set[str]] = {}
    blocked_aliases: set[str] = set()
    reference_issues: list[dict[str, Any]] = []
    for row_number, row in enumerate(
        _records(path, "Alias_instanceType", ("Alias", "Original")),
        start=2,
    ):
        alias = row["Alias"].strip()
        original = row["Original"].strip()
        alias_key = normalize_reference_key(alias)
        if not alias or not original:
            if alias_key:
                blocked_aliases.add(alias_key)
                alias_issues.setdefault(alias_key, set()).add(original)
            reference_issues.append(
                {
                    "sheet": "Alias_instanceType",
                    "row": row_number,
                    "issue": "missing_alias_or_original",
                    "alias": alias,
                    "original": original,
                }
            )
            continue
        raw_alias_targets.setdefault(alias_key, set()).add(original)
        canonical_candidates = instance_types.get(
            normalize_reference_key(original),
            set(),
        )
        if not canonical_candidates:
            blocked_aliases.add(alias_key)
            alias_issues.setdefault(alias_key, set()).add(original)
            reference_issues.append(
                {
                    "sheet": "Alias_instanceType",
                    "row": row_number,
                    "issue": "target_not_in_instance_type_catalog",
                    "alias": alias,
                    "original": original,
                }
            )
            continue
        alias_values.setdefault(alias_key, set()).update(canonical_candidates)
        alias_pair_counts[(alias_key, original)] += 1

    for (alias_key, original), count in alias_pair_counts.items():
        if count > 1:
            reference_issues.append(
                {
                    "sheet": "Alias_instanceType",
                    "issue": "duplicate_alias_mapping",
                    "alias_key": alias_key,
                    "original": original,
                    "duplicate_rows": count,
                }
            )
    for alias_key, targets in raw_alias_targets.items():
        if len(targets) > 1:
            blocked_aliases.add(alias_key)
            alias_issues.setdefault(alias_key, set()).update(targets)
            reference_issues.append(
                {
                    "sheet": "Alias_instanceType",
                    "issue": "conflicting_alias_targets",
                    "alias_key": alias_key,
                    "targets": sorted(targets),
                }
            )
    for alias_key in blocked_aliases:
        alias_issues.setdefault(alias_key, set()).update(
            alias_values.pop(alias_key, set())
        )
    for alias_key, candidates in alias_values.items():
        if len(candidates) > 1:
            reference_issues.append(
                {
                    "sheet": "Alias_instanceType",
                    "issue": "ambiguous_alias",
                    "alias_key": alias_key,
                    "candidates": sorted(candidates),
                }
            )

    return MasterListReference(
        benchmark_names=benchmark_names,
        benchmark_categories=benchmark_categories,
        instance_types=instance_types,
        instance_type_aliases=alias_values,
        instance_type_alias_issues=alias_issues,
        cloud_providers=cloud_providers,
        sut_types=sut_types,
        cpu_models=cpu_models,
        processor_families=processor_families,
        processor_vendors=processor_vendors,
        server_manufacturers=server_manufacturers,
        server_models=server_models,
        bios_enums=bios_enums,
        reference_issues=reference_issues,
    )


def standardize_documents(
    dataset: GeneratedDataset,
    reference: MasterListReference,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply unique exact/alias matches and report unknown or ambiguous values."""
    corrections: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    def apply_lookup(
        collection: str,
        document: dict[str, Any],
        parent: dict[str, Any],
        key: str,
        field_path: str,
        lookup: dict[str, set[str]],
        sheet_name: str,
    ) -> set[str]:
        value = parent.get(key)
        if not isinstance(value, str) or not value.strip():
            return set()
        candidates = lookup.get(normalize_reference_key(value), set())
        document_id = str(document.get("_id", "missing-id"))
        if len(candidates) == 1:
            canonical = next(iter(candidates))
            if value != canonical:
                parent[key] = canonical
                corrections.append(
                    {
                        "collection_name": collection,
                        "document_id": document_id,
                        "field_path": field_path,
                        "action": "canonicalized_from_masterlist",
                        "original_value": value,
                        "corrected_value": canonical,
                        "reference_sheet": sheet_name,
                        "match_method": "normalized_exact",
                        "confidence": 1.0,
                    }
                )
            return candidates
        issue = "ambiguous_masterlist_match" if candidates else "unmapped_masterlist_value"
        findings.append(
            {
                "rule_id": "semantic.masterlist_match",
                "defect_type": (
                    "semantic_ambiguity" if candidates else "semantic_unmapped"
                ),
                "collection_name": collection,
                "document_id": document_id,
                "field_path": field_path,
                "severity": "review",
                "message": (
                    "MasterList match is ambiguous; value was left unchanged."
                    if candidates
                    else "No exact MasterList match; value was left unchanged."
                ),
                "observed": value,
                "candidate_values": sorted(candidates),
                "reference_sheet": sheet_name,
                "issue": issue,
                "confidence": 0.0,
            }
        )
        return set()

    for execution in dataset.benchmark_executions:
        benchmark_key = normalize_reference_key(
            str(execution.get("benchmark_name", ""))
        )
        benchmark_matches = apply_lookup(
            "benchmark_executions",
            execution,
            execution,
            "benchmark_name",
            "benchmark_name",
            reference.benchmark_names,
            "Benchmark",
        )
        if len(benchmark_matches) == 1:
            category_candidates = reference.benchmark_categories.get(
                benchmark_key,
                set(),
            )
            category = execution.get("benchmark_category")
            document_id = str(execution.get("_id", "missing-id"))
            if len(category_candidates) == 1 and isinstance(category, str) and category:
                canonical_category = next(iter(category_candidates))
                if category != canonical_category:
                    execution["benchmark_category"] = canonical_category
                    corrections.append(
                        {
                            "collection_name": "benchmark_executions",
                            "document_id": document_id,
                            "field_path": "benchmark_category",
                            "action": "canonicalized_from_masterlist",
                            "original_value": category,
                            "corrected_value": canonical_category,
                            "reference_sheet": "Benchmark",
                            "match_method": "benchmark_name_reference",
                            "confidence": 1.0,
                        }
                    )
            elif len(category_candidates) > 1:
                findings.append(
                    {
                        "rule_id": "semantic.masterlist_match",
                        "defect_type": "semantic_ambiguity",
                        "collection_name": "benchmark_executions",
                        "document_id": document_id,
                        "field_path": "benchmark_category",
                        "severity": "review",
                        "message": (
                            "Benchmark maps to multiple categories; category was "
                            "left unchanged."
                        ),
                        "observed": category,
                        "candidate_values": sorted(category_candidates),
                        "reference_sheet": "Benchmark",
                        "confidence": 0.0,
                    }
                )

        metadata = execution.get("sut_instance_metadata")
        if isinstance(metadata, dict):
            instance_type = metadata.get("instance_type")
            if isinstance(instance_type, str) and instance_type.strip():
                instance_key = normalize_reference_key(instance_type)
                direct = reference.instance_types.get(instance_key, set())
                alias_candidates = reference.instance_type_alias_issues.get(
                    instance_key,
                    set(),
                )
                if direct:
                    apply_lookup(
                        "benchmark_executions",
                        execution,
                        metadata,
                        "instance_type",
                        "sut_instance_metadata.instance_type",
                        reference.instance_types,
                        "instanceType",
                    )
                elif alias_candidates:
                    findings.append(
                        {
                            "rule_id": "semantic.masterlist_match",
                            "defect_type": (
                                "semantic_ambiguity"
                                if len(alias_candidates) > 1
                                else "semantic_unmapped"
                            ),
                            "collection_name": "benchmark_executions",
                            "document_id": str(
                                execution.get("_id", "missing-id")
                            ),
                            "field_path": (
                                "sut_instance_metadata.instance_type"
                            ),
                            "severity": "review",
                            "message": (
                                "MasterList alias is conflicting or invalid; "
                                "the instance type was left unchanged."
                            ),
                            "observed": instance_type,
                            "candidate_values": sorted(alias_candidates),
                            "reference_sheet": "Alias_instanceType",
                            "confidence": 0.0,
                        }
                    )
                else:
                    apply_lookup(
                        "benchmark_executions",
                        execution,
                        metadata,
                        "instance_type",
                        "sut_instance_metadata.instance_type",
                        reference.instance_type_aliases,
                        "Alias_instanceType",
                    )
            apply_lookup(
                "benchmark_executions",
                execution,
                metadata,
                "sut_type",
                "sut_instance_metadata.sut_type",
                reference.sut_types,
                "sutType",
            )
            apply_lookup(
                "benchmark_executions",
                execution,
                metadata,
                "cloud_provider",
                "sut_instance_metadata.cloud_provider",
                reference.cloud_providers,
                "instanceType",
            )

    for profile in dataset.platform_profiles:
        platform_profile = profile.get("platform_profile")
        if not isinstance(platform_profile, dict):
            continue
        summary = platform_profile.get("Summary")
        if not isinstance(summary, dict):
            continue
        server = summary.get("Server")
        if isinstance(server, dict):
            apply_lookup(
                "platform_profiles",
                profile,
                server,
                "CPUModel",
                "platform_profile.Summary.Server.CPUModel",
                reference.cpu_models,
                "CPUModel",
            )
            apply_lookup(
                "platform_profiles",
                profile,
                server,
                "Manufacturer",
                "platform_profile.Summary.Server.Manufacturer",
                reference.server_manufacturers,
                "ServerOEM",
            )
            apply_lookup(
                "platform_profiles",
                profile,
                server,
                "Model",
                "platform_profile.Summary.Server.Model",
                reference.server_models,
                "ServerOEM",
            )

        bios = summary.get("BIOS")
        if isinstance(bios, dict):
            for field_name in list(bios):
                enum = reference.bios_enums.get(
                    normalize_reference_key(str(field_name))
                )
                if enum is None:
                    continue
                canonical_field, allowed_values = enum
                document_id = str(profile.get("_id", "missing-id"))
                if field_name != canonical_field:
                    if canonical_field in bios:
                        findings.append(
                            {
                                "rule_id": "semantic.masterlist_field",
                                "defect_type": "semantic_ambiguity",
                                "collection_name": "platform_profiles",
                                "document_id": document_id,
                                "field_path": (
                                    "platform_profile.Summary.BIOS."
                                    f"{field_name}"
                                ),
                                "severity": "review",
                                "message": (
                                    "Canonical BIOS field already exists; "
                                    "the key was left unchanged."
                                ),
                                "observed": field_name,
                                "candidate_values": [canonical_field],
                                "reference_sheet": "ENUMs",
                                "confidence": 0.0,
                            }
                        )
                        continue
                    bios[canonical_field] = bios.pop(field_name)
                    corrections.append(
                        {
                            "collection_name": "platform_profiles",
                            "document_id": document_id,
                            "field_path": (
                                "platform_profile.Summary.BIOS."
                                f"{field_name}"
                            ),
                            "action": "canonicalized_field_from_masterlist",
                            "original_value": field_name,
                            "corrected_value": canonical_field,
                            "reference_sheet": "ENUMs",
                            "match_method": "normalized_exact",
                            "confidence": 1.0,
                        }
                    )
                apply_lookup(
                    "platform_profiles",
                    profile,
                    bios,
                    canonical_field,
                    f"platform_profile.Summary.BIOS.{canonical_field}",
                    allowed_values,
                    "ENUMs",
                )

    for processor in dataset.processor_catalog:
        apply_lookup(
            "processor_catalog",
            processor,
            processor,
            "codename",
            "codename",
            reference.processor_families,
            "CPUModel",
        )
        apply_lookup(
            "processor_catalog",
            processor,
            processor,
            "vendor",
            "vendor",
            reference.processor_vendors,
            "CPUModel",
        )

    return corrections, findings
