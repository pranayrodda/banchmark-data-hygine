from __future__ import annotations

import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree


_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_DOCUMENT_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


@dataclass(frozen=True)
class DictionaryField:
    path: str
    data_type: str
    required: bool
    description: str
    samples: str


def _column_index(cell_reference: str) -> int:
    letters = re.match(r"[A-Z]+", cell_reference)
    if letters is None:
        raise ValueError(f"Invalid spreadsheet cell reference: {cell_reference}")
    index = 0
    for letter in letters.group(0):
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    return [
        "".join(node.itertext())
        for node in root.findall(f"{{{_MAIN_NS}}}si")
    ]


def _sheet_path(archive: zipfile.ZipFile, sheet_name: str) -> str:
    workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    relationships = ElementTree.fromstring(
        archive.read("xl/_rels/workbook.xml.rels")
    )
    relationship_targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall(
            f"{{{_PACKAGE_REL_NS}}}Relationship"
        )
    }

    for sheet in workbook.findall(
        f".//{{{_MAIN_NS}}}sheet"
    ):
        if sheet.attrib.get("name") != sheet_name:
            continue
        relationship_id = sheet.attrib[f"{{{_DOCUMENT_REL_NS}}}id"]
        target = relationship_targets[relationship_id]
        if target.startswith("/"):
            return target.lstrip("/")
        return posixpath.normpath(posixpath.join("xl", target))
    raise ValueError(f"Workbook has no {sheet_name!r} worksheet")


def _cell_value(
    cell: ElementTree.Element,
    shared_strings: list[str],
) -> str:
    value = cell.find(f"{{{_MAIN_NS}}}v")
    if cell.attrib.get("t") == "s" and value is not None:
        return shared_strings[int(value.text or "0")]
    if cell.attrib.get("t") == "inlineStr":
        inline = cell.find(f"{{{_MAIN_NS}}}is")
        return "" if inline is None else "".join(inline.itertext())
    return "" if value is None or value.text is None else value.text


def read_worksheet_rows(path: Path, sheet_name: str) -> list[list[str]]:
    """Read worksheet values from an XLSX file without changing the source workbook."""
    with zipfile.ZipFile(path) as archive:
        shared_strings = _shared_strings(archive)
        worksheet = ElementTree.fromstring(
            archive.read(_sheet_path(archive, sheet_name))
        )

    rows: list[list[str]] = []
    for row in worksheet.findall(
        f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"
    ):
        cells: dict[int, str] = {}
        for cell in row.findall(f"{{{_MAIN_NS}}}c"):
            index = _column_index(cell.attrib["r"])
            cells[index] = _cell_value(cell, shared_strings).strip()
        if cells:
            values = [""] * (max(cells) + 1)
            for index, value in cells.items():
                values[index] = value
            rows.append(values)
    return rows


def read_processor_catalog_fields(path: Path) -> list[DictionaryField]:
    """Read the processor_catalog field rows from the supplied XLSX dictionary."""
    fields: list[DictionaryField] = []
    for values in read_worksheet_rows(path, "processor_catalog"):
        values = (values + [""] * 5)[:5]
        field_path, data_type, required, description, samples = values
        if not field_path or field_path.startswith("---") or field_path == "Field / Path":
            continue
        fields.append(
            DictionaryField(
                path=field_path,
                data_type=data_type,
                required=required.casefold() == "yes",
                description=description,
                samples=samples,
            )
        )

    if not fields:
        raise ValueError("The processor_catalog worksheet contains no field rows")
    return fields


def processor_catalog_schema(
    fields: list[DictionaryField],
) -> dict[str, object]:
    """Build a validation profile from dictionary paths and explicit type assumptions."""
    root_required = {
        field.path
        for field in fields
        if field.required
        and "." not in field.path
        and "[]" not in field.path
        and field.path != "_id"
    }
    specs_required = {
        field.path.removeprefix("specs.")
        for field in fields
        if field.required
        and field.path.startswith("specs.")
        and "[]" not in field.path
    }

    specs_properties: dict[str, object] = {
        "base_clock_ghz": {"type": "string"},
        "boost_clock_ghz": {"type": "string"},
        "cores": {"type": ["string", "integer"]},
        "default_tdp_w": {"type": "string"},
        "features": {"type": "array", "items": {"type": ["string", "null"]}},
        "l3_cache_mb": {"type": "string"},
        "max_memory_gb": {"type": ["number", "string", "null"]},
        "memory_channels": {"type": ["integer", "null"]},
        "memory_types": {"type": "array", "items": {"type": ["string", "null"]}},
        "pcie_gen": {"type": ["integer", "number", "string", "null"]},
        "pcie_lanes": {"type": ["integer", "null"]},
        "threads": {"type": ["string", "integer"]},
    }
    root_properties: dict[str, object] = {
        "_id": {
            "type": "object",
            "properties": {"$oid": {"type": "string"}},
            "required": ["$oid"],
        },
        "codename": {"type": "string"},
        "is_competitor": {"type": ["boolean", "null"]},
        "launch_quarter": {"type": ["string", "null"]},
        "metadata": {"type": "array", "items": {"type": ["string", "null"]}},
        "process_tech_nm": {"type": ["integer", "number", "string", "null"]},
        "processor_key": {"type": "string"},
        "product_line": {"type": ["string", "null"]},
        "segment": {"type": ["string", "null"]},
        "sku": {"type": "string"},
        "specs": {
            "type": "object",
            "properties": specs_properties,
            "required": sorted(specs_required),
        },
        "tags": {"type": "array", "items": {"type": ["string", "null"]}},
        "type": {"type": "string"},
        "uarch": {"type": ["string", "null"]},
        "vendor": {"type": ["string", "null"]},
    }

    missing_properties = root_required - root_properties.keys()
    if missing_properties:
        raise ValueError(
            "No processor_catalog type assumption is defined for required "
            f"dictionary fields: {sorted(missing_properties)}"
        )

    return {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": root_properties,
        "required": ["_id", *sorted(root_required)],
    }
