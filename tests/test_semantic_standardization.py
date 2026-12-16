from __future__ import annotations

import copy
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from backend.app.hygiene.masterlist import load_masterlist, standardize_documents
from backend.app.hygiene.pipeline import run_cleaning_pipeline
from backend.app.synthetic_data.generator import GeneratedDataset, generate_dataset
from backend.app.synthetic_data.schema_validation import load_reference_validators


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _column_name(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _write_masterlist(path: Path) -> None:
    sheets = {
        "Benchmark": [
            ["benchmarkType", "benchmarkCategory"],
            ["HPL", "HPC"],
        ],
        "instanceType": [
            ["instanceType", "CPUModel", "CloudProvider", "Family"],
            ["m5.4xlarge", "9654", "AWS", "Genoa"],
            ["m6a.2xlarge", "9654", "AWS", "Genoa"],
            ["m6a2xlarge", "9654", "AWS", "Genoa"],
        ],
        "sutType": [["sutType"], ["Server"], ["Cloud"]],
        "CPUModel": [
            ["CPUModel", "Family", "Model", "CPUManufacturer"],
            ["9654", "Genoa", "AMD EPYC 9654", "AMD"],
        ],
        "ServerOEM": [
            ["Manufacturer", "Model"],
            ["Dell Technologies Inc.", "PowerEdge R760"],
        ],
        "ENUMs": [
            ["Fields", "ENUM"],
            ["SMTControl", "Auto, Enabled, Disabled"],
            ["SVMMode", "Enabled, Disabled"],
        ],
        "Alias_instanceType": [
            ["Alias", "Original"],
            ["m5.4xl", "m5.4xlarge"],
            ["m5.4xl", "m5.4xlarge"],
            ["m6a2xl", "m6a.2xlarge"],
            ["m6a2xl", "m6a2xlarge"],
            ["bad-alias", "not-a-catalog-instance"],
            ["m5.4xlarge", "not-a-catalog-instance"],
        ],
    }

    workbook = ET.Element(f"{{{MAIN_NS}}}workbook")
    workbook_sheets = ET.SubElement(workbook, f"{{{MAIN_NS}}}sheets")
    relationships = ET.Element(f"{{{PACKAGE_NS}}}Relationships")
    shared_strings: list[str] = []
    for index, (name, _) in enumerate(sheets.items(), start=1):
        sheet = ET.SubElement(
            workbook_sheets,
            f"{{{MAIN_NS}}}sheet",
            {
                "name": name,
                "sheetId": str(index),
                f"{{{REL_NS}}}id": f"rId{index}",
            },
        )
        ET.SubElement(
            relationships,
            f"{{{PACKAGE_NS}}}Relationship",
            {
                "Id": f"rId{index}",
                "Type": (
                    "http://schemas.openxmlformats.org/officeDocument/2006/"
                    "relationships/worksheet"
                ),
                "Target": f"worksheets/sheet{index}.xml",
            },
        )
        del sheet

    strings = ET.Element(f"{{{MAIN_NS}}}sst", {"count": "0", "uniqueCount": "0"})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            ET.tostring(workbook, encoding="utf-8", xml_declaration=True),
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            ET.tostring(relationships, encoding="utf-8", xml_declaration=True),
        )
        for sheet_index, rows in enumerate(sheets.values(), start=1):
            root = ET.Element(f"{{{MAIN_NS}}}worksheet")
            sheet_data = ET.SubElement(root, f"{{{MAIN_NS}}}sheetData")
            for row_index, row_values in enumerate(rows, start=1):
                row = ET.SubElement(sheet_data, f"{{{MAIN_NS}}}row", {"r": str(row_index)})
                for column_index, value in enumerate(row_values, start=1):
                    if value not in shared_strings:
                        shared_strings.append(value)
                    cell = ET.SubElement(
                        row,
                        f"{{{MAIN_NS}}}c",
                        {
                            "r": f"{_column_name(column_index)}{row_index}",
                            "t": "s",
                        },
                    )
                    ET.SubElement(cell, f"{{{MAIN_NS}}}v").text = str(
                        shared_strings.index(value)
                    )
            archive.writestr(
                f"xl/worksheets/sheet{sheet_index}.xml",
                ET.tostring(root, encoding="utf-8", xml_declaration=True),
            )

        strings.attrib["count"] = str(len(shared_strings))
        strings.attrib["uniqueCount"] = str(len(shared_strings))
        for value in shared_strings:
            item = ET.SubElement(strings, f"{{{MAIN_NS}}}si")
            ET.SubElement(item, f"{{{MAIN_NS}}}t").text = value
        archive.writestr(
            "xl/sharedStrings.xml",
            ET.tostring(strings, encoding="utf-8", xml_declaration=True),
        )


def _dataset() -> GeneratedDataset:
    return GeneratedDataset(
        benchmark_executions=[
            {
                "_id": "execution-1",
                "benchmark_name": "hPl",
                "benchmark_category": "hpc",
                "sut_instance_metadata": {
                    "instance_type": "m5.4XL",
                    "sut_type": "server",
                    "cloud_provider": "aws",
                },
            },
            {
                "_id": "execution-2",
                "benchmark_name": "HPL",
                "benchmark_category": "HPC",
                "sut_instance_metadata": {
                    "instance_type": "m6a2xl",
                },
            },
            {
                "_id": "execution-3",
                "benchmark_name": "HPL",
                "benchmark_category": "HPC",
                "sut_instance_metadata": {
                    "instance_type": "m5.4xlarge",
                },
            },
        ],
        benchmark_iterations=[],
        platform_profiles=[
            {
                "_id": "profile-1",
                "platform_profile": {
                    "Summary": {
                        "Server": {
                            "CPUModel": "AMD EPYC 9654",
                            "Manufacturer": "dell technologies inc.",
                            "Model": "poweredge r760",
                        },
                        "BIOS": {
                            "smtcontrol": "enabled",
                            "SVMMode": "enabled",
                        },
                    }
                },
            }
        ],
        processor_catalog=[
            {"_id": "processor-1", "codename": "genoa", "vendor": "amd"}
        ],
        synthetic_defect_ground_truth=[],
        processor_dictionary_fields=[],
    )


def test_masterlist_loader_reports_duplicate_and_ambiguous_aliases(tmp_path) -> None:
    workbook = tmp_path / "MasterList_v3.xlsx"
    _write_masterlist(workbook)

    reference = load_masterlist(workbook)

    issue_types = {issue["issue"] for issue in reference.reference_issues}
    assert "duplicate_alias_mapping" in issue_types
    assert "conflicting_alias_targets" in issue_types
    assert "target_not_in_instance_type_catalog" in issue_types
    assert reference.instance_type_aliases["m54xl"] == {"m5.4xlarge"}
    assert "m6a2xl" not in reference.instance_type_aliases
    assert reference.instance_type_alias_issues["m6a2xl"] == {
        "m6a.2xlarge",
        "m6a2xlarge",
    }


def test_standardization_applies_unique_matches_and_flags_ambiguity(tmp_path) -> None:
    workbook = tmp_path / "MasterList_v3.xlsx"
    _write_masterlist(workbook)
    dataset = _dataset()
    reference = load_masterlist(workbook)

    corrections, findings = standardize_documents(dataset, reference)

    first = dataset.benchmark_executions[0]
    assert first["benchmark_name"] == "HPL"
    assert first["benchmark_category"] == "HPC"
    assert first["sut_instance_metadata"] == {
        "instance_type": "m5.4xlarge",
        "sut_type": "Server",
        "cloud_provider": "AWS",
    }
    assert dataset.benchmark_executions[1]["sut_instance_metadata"]["instance_type"] == "m6a2xl"
    assert (
        dataset.benchmark_executions[2]["sut_instance_metadata"]["instance_type"]
        == "m5.4xlarge"
    )
    assert not any(
        finding["document_id"] == "execution-3"
        and finding["field_path"] == "sut_instance_metadata.instance_type"
        for finding in findings
    )

    server = dataset.platform_profiles[0]["platform_profile"]["Summary"]["Server"]
    bios = dataset.platform_profiles[0]["platform_profile"]["Summary"]["BIOS"]
    assert server == {
        "CPUModel": "AMD EPYC 9654",
        "Manufacturer": "Dell Technologies Inc.",
        "Model": "PowerEdge R760",
    }
    assert bios == {"SMTControl": "Enabled", "SVMMode": "Enabled"}
    assert dataset.processor_catalog[0] == {
        "_id": "processor-1",
        "codename": "Genoa",
        "vendor": "AMD",
    }

    ambiguous = [
        finding
        for finding in findings
        if finding["document_id"] == "execution-2"
        and finding["field_path"] == "sut_instance_metadata.instance_type"
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0]["defect_type"] == "semantic_ambiguity"
    assert ambiguous[0]["candidate_values"] == [
        "m6a.2xlarge",
        "m6a2xlarge",
    ]
    assert all(correction["confidence"] == 1.0 for correction in corrections)


def test_pipeline_applies_masterlist_stage_without_mutating_source(tmp_path) -> None:
    workbook = tmp_path / "MasterList_v3.xlsx"
    _write_masterlist(workbook)
    dataset = generate_dataset(
        SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"
    )
    dataset.benchmark_executions[0]["benchmark_name"] = "hPl"
    dataset.benchmark_executions[0]["benchmark_category"] = "hpc"
    original = copy.deepcopy(dataset.documents_by_collection())

    result = run_cleaning_pipeline(
        dataset,
        load_reference_validators(SAMPLE_DATA),
        load_masterlist(workbook),
    )

    assert dataset.documents_by_collection() == original
    assert any(
        item.get("reference_sheet") == "Benchmark"
        and item["action"] == "canonicalized_from_masterlist"
        for item in result.corrections
    )
    assert any(
        item["rule_id"] == "semantic.masterlist_match"
        for item in result.findings
    )
    assert result.reference_issues
