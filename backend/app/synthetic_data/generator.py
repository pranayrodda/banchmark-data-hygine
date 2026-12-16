from __future__ import annotations

import copy
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId

from .data_dictionary import (
    DictionaryField,
    processor_catalog_schema,
    read_processor_catalog_fields,
)


DEFAULT_SEED = 20261216
EXECUTION_COUNT = 100
ITERATION_COUNT = 300
PLATFORM_PROFILE_COUNT = 100
PROCESSOR_COUNT = 20
GROUND_TRUTH_COLLECTION = "synthetic_defect_ground_truth"

_BENCHMARKS = (
    ("HPC", "HPL", "hpl"),
    ("AI/ML", "LLM Inference", "throughput(tokens/second)"),
    ("Storage", "FIO", "read__avg__latency"),
    ("Database", "TPC-C", "tpm"),
    ("Network", "uperf", "transfer_per_sec"),
)
_PROCESSORS = (
    ("Genoa", "AMD EPYC", "AMD", "cpu"),
    ("Turin", "AMD EPYC", "AMD", "cpu"),
    ("Sapphire Rapids", "Intel Xeon", "Intel", "cpu"),
    ("Emerald Rapids", "Intel Xeon", "Intel", "cpu"),
    ("MI300X", "AMD Instinct", "AMD", "gpu"),
)
_ANCHOR = datetime(2026, 1, 1, tzinfo=timezone.utc)


@dataclass
class GeneratedDataset:
    benchmark_executions: list[dict[str, Any]]
    benchmark_iterations: list[dict[str, Any]]
    platform_profiles: list[dict[str, Any]]
    processor_catalog: list[dict[str, Any]]
    synthetic_defect_ground_truth: list[dict[str, Any]]
    processor_dictionary_fields: list[DictionaryField]

    def documents_by_collection(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "benchmark_executions": self.benchmark_executions,
            "benchmark_iterations": self.benchmark_iterations,
            "platform_profiles": self.platform_profiles,
            "processor_catalog": self.processor_catalog,
            GROUND_TRUTH_COLLECTION: self.synthetic_defect_ground_truth,
        }


def _new_id(rng: random.Random) -> ObjectId:
    return ObjectId(rng.randbytes(12))


def _when(day_offset: int, minute_offset: int = 0) -> datetime:
    return _ANCHOR + timedelta(days=day_offset, minutes=minute_offset)


def _metric_value(rng: random.Random, benchmark_index: int) -> float:
    return round(rng.uniform(50.0, 250.0) * (benchmark_index + 1), 3)


def _build_processor_catalog(
    rng: random.Random,
    dictionary_fields: list[DictionaryField],
    processor_ids: list[ObjectId],
) -> list[dict[str, Any]]:
    required_paths = {
        field.path
        for field in dictionary_fields
        if field.required
    }
    expected_paths = {
        "codename",
        "processor_key",
        "sku",
        "type",
        "vendor",
        "specs",
        "tags",
        "metadata",
    }
    if not expected_paths <= required_paths:
        raise ValueError(
            "The processor_catalog dictionary is missing expected required paths: "
            f"{sorted(expected_paths - required_paths)}"
        )

    documents: list[dict[str, Any]] = []
    for index in range(PROCESSOR_COUNT):
        codename, family, vendor, processor_type = _PROCESSORS[index % len(_PROCESSORS)]
        is_cloud_instance = index % 5 == 4
        sku_number = 9000 + index
        specs: dict[str, Any] = {
            "base_clock_ghz": "" if is_cloud_instance else f"{rng.uniform(2.0, 3.2):.1f}GHz",
            "boost_clock_ghz": "" if is_cloud_instance else f"Up to {rng.uniform(3.5, 5.0):.1f}GHz",
            "cores": rng.randint(4, 128) if is_cloud_instance else str(rng.choice((16, 32, 64, 96, 128))),
            "default_tdp_w": "0" if is_cloud_instance else f"{rng.choice((120, 225, 280, 360, 500))}W",
            "features": [],
            "l3_cache_mb": "" if is_cloud_instance else f"{rng.choice((64, 128, 256, 384, 504))}MB",
            "max_memory_gb": None,
            "memory_channels": None,
            "memory_types": [],
            "pcie_gen": None,
            "pcie_lanes": None,
            "threads": "" if is_cloud_instance else str(rng.choice((32, 64, 128, 192, 256))),
        }
        documents.append(
            {
                "_id": processor_ids[index],
                "codename": codename,
                "is_competitor": None if index % 3 else processor_type == "cpu" and vendor == "Intel",
                "launch_quarter": None,
                "metadata": [],
                "process_tech_nm": None,
                "processor_key": "" if is_cloud_instance else f"{family} {sku_number}",
                "product_line": None,
                "segment": None,
                "sku": str(sku_number),
                "specs": specs,
                "tags": [],
                "type": processor_type,
                "uarch": None,
                "vendor": None if index % 4 == 0 else vendor,
            }
        )

    # Keep a unique ObjectId while duplicating the catalog identity of the first row.
    documents[-1] = {
        **copy.deepcopy(documents[0]),
        "_id": processor_ids[-1],
    }
    return documents


def _build_iteration(
    rng: random.Random,
    iteration_id: ObjectId,
    execution_id: ObjectId,
    execution_uuid: str,
    execution_index: int,
    iteration_index: int,
    benchmark_index: int,
) -> dict[str, Any]:
    _, _, metric_name = _BENCHMARKS[benchmark_index]
    primary_metric = _metric_value(rng, benchmark_index)
    metrics_info: dict[str, Any] = {
        "real": round(primary_metric / 10, 3),
        "sys": round(primary_metric / 20, 3),
        "user": round(primary_metric / 15, 3),
        metric_name: primary_metric,
    }
    return {
        "_id": iteration_id,
        "_migration_info": {"status": "synthetic", "mapped_fields": [], "unmapped_fields": []},
        "benchmark_execution_id": execution_id,
        "access_level": 2,
        "custom_tags": ["synthetic", "epwd-3.0"],
        "data_entitlement_tag": "synthetic-public",
        "director_group_id": None,
        "execution_uuid": execution_uuid,
        "history": [{"action": "created", "at": _when(execution_index, iteration_index)}],
        "instance_agg": [
            {
                "metric_name": metric_name,
                "sum": primary_metric,
                "average": primary_metric,
                "median": primary_metric,
            }
        ],
        "instance_data": [
            {
                "instance_index": 0,
                "instance_name": f"synthetic-node-{execution_index:03d}",
                "metrics_info": metrics_info,
            }
        ],
        "is_valid": {"value": True},
        "iteration_index": iteration_index,
        "iteration_uuid": str(uuid.UUID(int=rng.getrandbits(128))),
        "migrated": False,
        "run_index": 0,
        "sut_id": f"sut-{execution_index:03d}",
        "vp_group_id": None,
        "workload_profiler_url": f"https://example.invalid/workload/{iteration_id}",
        **(
            {"uperf": f"https://example.invalid/results/{iteration_id}.json"}
            if benchmark_index == 4
            else {}
        ),
    }


def _build_profile(
    rng: random.Random,
    profile_id: ObjectId,
    execution_id: ObjectId,
    execution_index: int,
) -> dict[str, Any]:
    processor_codename, processor_family, vendor, _ = _PROCESSORS[execution_index % len(_PROCESSORS)]
    serial = f"synthetic-{execution_index:04d}"
    return {
        "_id": profile_id,
        "benchmark_execution_id": execution_id,
        "migrated": False,
        "run": 0,
        "sut_id": f"sut-{execution_index:03d}",
        "platform_profile": {
            "platform_profiler_version": "3.0.1-synthetic",
            "platform_profiler_timestamp": _when(execution_index, 10),
            "platform_profiler_is_privileged": True,
            "workloadOrSutID": f"sut-{execution_index:03d}",
            "Summary": {
                "Server": {
                    "Model": f"Synthetic Server {execution_index % 8 + 1}",
                    "SKU": f"SYS-{execution_index % 1000:04d}",
                    "Manufacturer": vendor,
                    "Health": "OK",
                    "CPUModel": f"{processor_family} {processor_codename}",
                    "Region": "synthetic-lab",
                },
                "BIOS": {
                    "BIOSVersion": "1.0-synthetic",
                    "PowerProfile": "Maximum Performance",
                    "CorePerformanceBoost": "Enabled",
                },
                "CPU": {
                    "Architecture": "x86_64",
                    "Socket(s)": "2",
                    "CPU(s)": rng.choice((64, 96, 128)),
                    "Thread(s)PerCore": 2,
                    "Core(s)PerSocket": 32,
                    "CPUMaxMHz": round(rng.uniform(3500, 5000), 2),
                    "L3Cache": "384MB",
                    "CCDCount": 12,
                    "CorePerCCD": 8,
                    "L3CacheInstances": 12,
                    "Microcode": "synthetic-microcode",
                },
                "OS": {
                    "SystemType": "Linux",
                    "HypervisorVendor": "None",
                    "OperatingSystem": "Ubuntu 24.04 LTS",
                    "Kernel": "6.8.0-synthetic",
                    "NUMAnode(s)": 4,
                },
                "Memory": {
                    "DIMMSize": "64GB",
                    "Manufacturer": "Synthetic Memory",
                    "MemoryModuleType": "DDR5",
                    "OperatingSpeedMhz": 4800,
                    "AllowedSpeedMHz": 5200,
                    "Total": "512GB",
                    "MemoryChannels": 12,
                    "Channels": [{"Locator": "CPU0_DIMM0", "DIMMCount": 1}],
                },
                "Network": [
                    {"Name": "eth0", "Product": "Synthetic NIC", "Speed": "100Gbps", "LinkDetected": "yes"}
                ],
                "Disk": [{"Name": "nvme0n1", "Size": "2TB"}],
                "Tunings": {
                    "TransparentHugepage": "always",
                    "HugePagesTotal": "0",
                    "Governor": {"cpu0": "performance"},
                    "Driver": {"eth0": "synthetic"},
                    "SyntheticSchedulerProfile": "balanced",
                },
                "Vulnerability": {
                    "SpectreV1": "Mitigation; synthetic state",
                    "SpectreV2": "Mitigation; synthetic state",
                },
            },
            "Chassis": [
                {
                    "ID": f"chassis-{serial}",
                    "Manufacturer": vendor,
                    "Model": "Synthetic Chassis",
                    "PowerState": "On",
                    "Health": "OK",
                    "Systems": [
                        {
                            "ID": f"system-{serial}",
                            "Manufacturer": vendor,
                            "PowerState": "On",
                            "Model": f"Synthetic {processor_codename}",
                            "Count": 1,
                            "SKU": f"CPU-{execution_index:04d}",
                            "SystemType": "Physical",
                            "BIOS": {
                                "BIOSVersion": "1.0-synthetic",
                                "BIOSDate": "2026-01-01",
                                "FirmwareVersion": "1.0-synthetic",
                                "Attributes": {
                                    "PowerProfile": "Maximum Performance",
                                    "CorePerformanceBoost": "Enabled",
                                    "SyntheticVendorSetting": rng.choice(("Enabled", "Auto")),
                                },
                            },
                            "OS": {
                                "BIOS": {
                                    "BIOSVersion": "1.0-synthetic",
                                    "BIOSDate": "2026-01-01",
                                    "BIOSVendor": vendor,
                                    "ProductName": "Synthetic platform",
                                },
                                "Uptime": "1 day",
                                "SystemType": "Linux",
                                "HypervisorVendor": "None",
                                "StaticHostname": f"synthetic-host-{execution_index:03d}",
                                "OperatingSystem": "Ubuntu 24.04 LTS",
                                "Kernel": "6.8.0-synthetic",
                                "Architecture": "x86_64",
                                "CPU(s)": 64,
                                "Thread(s)PerCore": 2,
                                "Core(s)PerSocket": 32,
                                "Socket(s)": 2,
                                "Model": f"{processor_family} {processor_codename}",
                                "Memory": {"total": "512GB", "used": "128GB", "free": "384GB", "type": "DDR5"},
                                "Disk": [{"Name": "nvme0n1", "Size": "2TB", "type": "nvme"}],
                                "Network": [{"IfName": "eth0", "Driver": "synthetic", "Status": "UP", "mtu": 9000}],
                                "PCI": [
                                    {
                                        "Bus": "0000:01:00.0",
                                        "Slot": "01:00.0",
                                        "Class": "0300",
                                        "Description": "Synthetic accelerator",
                                        "Device": "Synthetic Device",
                                        "Manufacturer": vendor,
                                        "NumaNode": 0,
                                    }
                                ],
                                "Tunings": {"TransparentHugepage": "always", "SyntheticSchedulerProfile": "balanced"},
                                "Vulnerability": {"SpectreV1": "Mitigation; synthetic state"},
                            },
                            "Processor": {
                                "Model": f"{processor_family} {processor_codename}",
                                "Manufacturer": vendor,
                                "Socket": "SP5",
                                "SerialNumber": serial,
                                "ProcessorArchitecture": "x86_64",
                                "InstructionSet": "x86-64",
                                "MaxSpeedMHz": 5000.0,
                                "CurrentClockSpeedMhz": 3200.0,
                                "TotalCores": 64,
                                "TotalThreads": 128,
                                "Characteristics": {
                                    "Id": f"cpu-{execution_index:03d}",
                                    "CPUFamily": processor_codename,
                                    "HyperThreadingCapable": True,
                                    "HyperThreadingEnabled": True,
                                    "TurboModeCapable": True,
                                    "TurboModeEnabled": True,
                                    "VirtualizationTechnologyCapable": True,
                                    "VirtualizationTechnologyEnabled": True,
                                },
                            },
                            "Memory": {
                                "Members": [
                                    {
                                        "ID": "DIMM0",
                                        "Manufacturer": "Synthetic Memory",
                                        "PartNumber": "SYN-64G",
                                        "SerialNumber": f"mem-{execution_index:04d}",
                                        "MemoryDeviceType": "DDR5",
                                        "MemoryModuleType": "RDIMM",
                                        "Capacity": "64GB",
                                        "DataWidthBits": 64,
                                        "BusWidthBits": 72,
                                        "OperatingSpeedMhz": 4800,
                                        "AllowedSpeedMHz": 5200,
                                        "RankCount": 2,
                                        "Channel": "A",
                                        "Status": {"Health": "OK", "State": "Enabled"},
                                    }
                                ],
                                "MemoryList": [{"BoardCpuNumber": "2", "BoardMemoryType": "DDR5"}],
                            },
                            "Network": {
                                "NetworkAdapters": [
                                    {
                                        "Name": "eth0",
                                        "LogicalName": "eth0",
                                        "ProductName": "Synthetic NIC",
                                        "PermanentMACAddress": "02:00:00:00:00:01",
                                        "LinkStatus": "Up",
                                        "CurrentLinkSpeed": "100Gbps",
                                        "CurrentLinkSpeedMbps": 100000,
                                        "PhysicalPorts": [{"MacAddress": "02:00:00:00:00:01", "LinkStatus": "Up"}],
                                    }
                                ],
                                "PCISlots": [
                                    {"ID": "slot-1", "Name": "PCIe Slot 1", "Technology": "PCIe", "LinkLanes": "x16", "Status": "Enabled"}
                                ],
                            },
                            "Storage": [
                                {
                                    "ID": "drive-0",
                                    "Description": "Synthetic NVMe",
                                    "Model": "SYN-NVME",
                                    "Manufacturer": "Synthetic Storage",
                                    "MediaType": "SSD",
                                    "DiskType": "NVMe",
                                    "CapacityBytes": 2000000000000,
                                    "Slot": "M.2-0",
                                    "sizeGiB": 1862.65,
                                    "partitions": [{"Number": 1, "Name": "root", "Start": "1MiB", "End": "100%", "Size": "2TB", "FileSystem": "ext4"}],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    }


def _defect(
    rng: random.Random,
    defect_type: str,
    collection_name: str,
    document_id: ObjectId,
    field_path: str,
    description: str,
    schema_violation: bool = False,
    related_document_id: ObjectId | None = None,
    expected_value: Any = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "_id": _new_id(rng),
        "seed": DEFAULT_SEED,
        "defect_type": defect_type,
        "collection_name": collection_name,
        "document_id": document_id,
        "field_path": field_path,
        "description": description,
        "schema_violation": schema_violation,
    }
    if related_document_id is not None:
        record["related_document_id"] = related_document_id
    if expected_value is not None:
        record["expected_value"] = expected_value
    return record


def generate_dataset(
    data_dictionary_path: Path,
    seed: int = DEFAULT_SEED,
) -> GeneratedDataset:
    rng = random.Random(seed)
    dictionary_fields = read_processor_catalog_fields(data_dictionary_path)
    processor_catalog_schema(dictionary_fields)

    execution_ids = [_new_id(rng) for _ in range(EXECUTION_COUNT)]
    iteration_ids = [_new_id(rng) for _ in range(ITERATION_COUNT)]
    profile_ids = [_new_id(rng) for _ in range(PLATFORM_PROFILE_COUNT)]
    processor_ids = [_new_id(rng) for _ in range(PROCESSOR_COUNT)]
    execution_uuids = [
        str(uuid.UUID(int=rng.getrandbits(128))) for _ in range(EXECUTION_COUNT)
    ]

    iterations: list[dict[str, Any]] = []
    iteration_groups: list[list[dict[str, Any]]] = []
    for execution_index, execution_id in enumerate(execution_ids):
        benchmark_index = execution_index % len(_BENCHMARKS)
        group: list[dict[str, Any]] = []
        for iteration_index in range(3):
            position = execution_index * 3 + iteration_index
            document = _build_iteration(
                rng,
                iteration_ids[position],
                execution_id,
                execution_uuids[execution_index],
                execution_index,
                iteration_index,
                benchmark_index,
            )
            group.append(document)
            iterations.append(document)
        iteration_groups.append(group)

    mismatch = iterations[3]
    mismatch["run_index"] = 1

    anomaly = iterations[6]
    anomaly_metric = _BENCHMARKS[2][2]
    anomaly["instance_data"][0]["metrics_info"][anomaly_metric] = 1_000_000_000.0
    anomaly["instance_agg"][0].update(
        {
            "sum": 1_000_000_000.0,
            "average": 1_000_000_000.0,
            "median": 1_000_000_000.0,
        }
    )

    profiles = [
        _build_profile(rng, profile_ids[index], execution_ids[index], index)
        for index in range(PLATFORM_PROFILE_COUNT)
    ]
    executions: list[dict[str, Any]] = []
    for index, execution_id in enumerate(execution_ids):
        category, benchmark_name, metric_name = _BENCHMARKS[index % len(_BENCHMARKS)]
        profile_id = profile_ids[index]
        group = iteration_groups[index]
        values = [
            child["instance_data"][0]["metrics_info"][metric_name]
            for child in group
        ]
        ordered_values = sorted(values)
        mean = round(sum(values) / len(values), 3)
        execution = {
            "_id": execution_id,
            "_migration_info": {"status": "synthetic", "schema_version": "3.0"},
            "acl": {
                "max_access_level": 4,
                "is_global": index % 4 == 0,
                "access_levels": [1, 2, 4],
                "vp_group_ids": [],
                "director_group_ids": [],
            },
            "benchmark_category": category,
            "benchmark_name": benchmark_name,
            "benchmark_versions": 3,
            "catalog_id": None,
            "catalog_name": f"Synthetic EPWD {category}",
            "created_by": "synthetic-generator",
            "created_on": _when(index, 1),
            "custom_tags": ["synthetic", category.casefold()],
            "cv_info": [
                {"level": level, metric_name: {"cv_percent_average": 1.5, "cv_percent_median": 1.2, "cv_percent_sum": 1.8}}
                for level in ("iteration", "run", "execution")
            ],
            "cv_percent": 1.5,
            "data_source": "synthetic",
            "deployment_type": "bare-metal" if index % 2 == 0 else "virtualized",
            "director_group_id": None,
            "end_time": _when(index, 20),
            "environment": "synthetic-lab" if index % 2 == 0 else "synthetic-cloud",
            "execution_agg": [
                {
                    "metric_name": metric_name,
                    "average": mean,
                    "median": ordered_values[1],
                    "sum": round(sum(values), 3),
                    "cv": {
                        "cv_percent_average": 1.5,
                        "cv_percent_median": 1.2,
                        "cv_percent_sum": 1.8,
                    },
                }
            ],
            "execution_uuid": execution_uuids[index],
            "finished_on": _when(index, 21),
            "group_id": f"group-{index % 10:02d}",
            "group_name": f"Synthetic Group {index % 10:02d}",
            "host_platform_profiler_id": profile_id,
            "host_platform_profiler_url": f"https://example.invalid/platform/{profile_id}",
            "is_lts_mode": index % 2 == 0,
            "is_move_to_athena": False,
            "migrated": False,
            "migration_execution_metadata": [],
            "multi_sut_agg": [
                {
                    "iteration_index": child["iteration_index"],
                    "metrics": [
                        {
                            "metric_name": metric_name,
                            "average": values[child["iteration_index"]],
                            "median": values[child["iteration_index"]],
                            "sum": values[child["iteration_index"]],
                        }
                    ],
                }
                for child in group
            ],
            "no_of_sut": 1,
            "postflight_results": {
                "postflight_check_status": "passed",
                "postflight_migration_only": False,
                "postflight_is_valid": True,
                "postflight_recovered_at": _when(index, 18),
                "postflight_started_at": _when(index, 19),
                "postflight_finished_at": _when(index, 20),
                "postflight_checks": {
                    "platform_summary": True,
                    "workload_profiler_url": True,
                    "run_configs": True,
                    "logs_info": True,
                    "cv_percent": True,
                    "failed_checks": [],
                },
            },
            "result_info": [
                {
                    "sut_id": f"sut-{index:03d}",
                    "sut_name": f"Synthetic SUT {index:03d}",
                    "source_artifact_location": f"https://example.invalid/artifacts/{execution_id}",
                    "logs_info": "synthetic://logs",
                    "host_platform_profiler_id": profile_id,
                    "host_platform_profiler_url": f"https://example.invalid/platform/{profile_id}",
                    "runs": [
                        {
                            "run_index": 0,
                            "run_name": "run-0",
                            "platform_profiler_id": profile_id,
                            "platform_profiler_url": f"https://example.invalid/platform/{profile_id}",
                            "iterations": [
                                {
                                    "iteration_index": child["iteration_index"],
                                    "iteration_id": child["_id"],
                                }
                                for child in group
                            ],
                            "iteration_agg": [
                                {
                                    "metric_name": metric_name,
                                    "average": mean,
                                    "median": ordered_values[1],
                                    "sum": round(sum(values), 3),
                                }
                            ],
                            "cv": {
                                metric_name: {
                                    "cv_percent_average": 1.5,
                                    "cv_percent_median": 1.2,
                                    "cv_percent_sum": 1.8,
                                }
                            },
                        }
                    ],
                    "run_agg": [
                        {
                            "metric_name": metric_name,
                            "average": mean,
                            "median": ordered_values[1],
                            "sum": round(sum(values), 3),
                        }
                    ],
                    "cv": {
                        metric_name: {
                            "cv_percent_average": 1.5,
                            "cv_percent_median": 1.2,
                        }
                    },
                }
            ],
            "result_type": "synthetic",
            "run_category": category,
            "run_configs": {
                "eco_system": "EPWD 3.0 synthetic",
                "benchmark_version": "3.0",
                "client_version": "1.0-synthetic",
                "number_of_runs": 1,
                "no_of_iterations": 3,
                "threads_per_workload_instance": 32,
                "cores": 64,
                "workload_instances": 1,
                "is_multi_instance_run": False,
                "workload": benchmark_name,
                "dataset": "synthetic-small",
                "batch_size": 16 if category == "AI/ML" else None,
                "runtime(secs)": 60,
                "SyntheticGeneratorSeed": seed,
            },
            "schedule_details": {
                "date": _when(index),
                "time": _when(index, 30),
                "no_of_runs": 1,
                "iteration_per_run": 3,
            },
            "start_time": _when(index, 2),
            "started_on": _when(index, 3),
            "status": "completed",
            "sut_instance_metadata": {
                "geo_location": "synthetic-lab",
                "cloud_provider": "synthetic",
                "instance_type": "bare-metal" if index % 2 == 0 else "synthetic-instance",
                "sut_type": "server",
                "cluster": f"cluster-{index % 5}",
                "node_name": f"node-{index:03d}",
            },
            "test_name": benchmark_name,
            "tester": "synthetic-generator",
            "updated_at": _when(index, 22),
            "updated_by": "synthetic-generator",
            "updated_on": _when(index, 23),
            "version_number": 2,
            "vp_group_id": None,
            "workflow_type": "synthetic-benchmark",
        }
        executions.append(execution)

    processors = _build_processor_catalog(rng, dictionary_fields, processor_ids)
    ground_truth: list[dict[str, Any]] = []

    missing_value = executions[0]
    missing_value.pop("environment")
    ground_truth.append(
        _defect(
            rng,
            "missing_value",
            "benchmark_executions",
            missing_value["_id"],
            "environment",
            "An optional environment value is intentionally omitted.",
        )
    )

    naming_record = executions[1]
    canonical_name = naming_record["benchmark_name"]
    naming_record["benchmark_name"] = canonical_name.lower()
    ground_truth.append(
        _defect(
            rng,
            "naming_inconsistency",
            "benchmark_executions",
            naming_record["_id"],
            "benchmark_name",
            "The benchmark name differs only by letter case.",
            expected_value=canonical_name,
        )
    )

    duplicate = processors[-1]
    ground_truth.append(
        _defect(
            rng,
            "duplicate_record",
            "processor_catalog",
            duplicate["_id"],
            "codename,sku",
            "This record duplicates the catalog identity of another record.",
            related_document_id=processors[0]["_id"],
        )
    )

    invalid_type = iterations[1]
    invalid_type["iteration_index"] = str(invalid_type["iteration_index"])
    ground_truth.append(
        _defect(
            rng,
            "invalid_data_type",
            "benchmark_iterations",
            invalid_type["_id"],
            "iteration_index",
            "An integer iteration index is intentionally stored as a string.",
            schema_violation=True,
            expected_value="integer",
        )
    )

    mismatch = iterations[3]
    ground_truth.append(
        _defect(
            rng,
            "configuration_mismatch",
            "benchmark_iterations",
            mismatch["_id"],
            "run_index",
            "The iteration's run index exceeds its execution's configured run count.",
            expected_value=0,
        )
    )

    anomaly = iterations[6]
    anomaly_metric = _BENCHMARKS[2][2]
    ground_truth.append(
        _defect(
            rng,
            "performance_anomaly",
            "benchmark_iterations",
            anomaly["_id"],
            f"instance_data.0.metrics_info.{anomaly_metric}",
            "An unusually large throughput/latency value is deliberately injected.",
            expected_value=1_000_000_000.0,
        )
    )

    missing_iterations = executions[3]
    missing_iterations["run_configs"]["no_of_iterations"] = 4
    ground_truth.append(
        _defect(
            rng,
            "missing_iteration",
            "benchmark_executions",
            missing_iterations["_id"],
            "run_configs.no_of_iterations",
            "Four iterations are declared, but only three child documents exist.",
            expected_value=4,
        )
    )

    broken_profile = profiles[4]
    broken_profile["benchmark_execution_id"] = _new_id(rng)
    ground_truth.append(
        _defect(
            rng,
            "broken_reference",
            "platform_profiles",
            broken_profile["_id"],
            "benchmark_execution_id",
            "This profile points to a non-existent execution.",
        )
    )

    # Ground truth uses the active seed, while each defect id is also deterministic.
    for record in ground_truth:
        record["seed"] = seed

    return GeneratedDataset(
        benchmark_executions=executions,
        benchmark_iterations=iterations,
        platform_profiles=profiles,
        processor_catalog=processors,
        synthetic_defect_ground_truth=ground_truth,
        processor_dictionary_fields=dictionary_fields,
    )


def verify_defect_ground_truth(dataset: GeneratedDataset) -> list[str]:
    documents = dataset.documents_by_collection()
    by_id = {
        collection: {str(document["_id"]): document for document in items}
        for collection, items in documents.items()
    }
    execution_ids = {str(item["_id"]) for item in dataset.benchmark_executions}
    iteration_by_id = {
        str(item["_id"]): item for item in dataset.benchmark_iterations
    }
    issues: list[str] = []

    for label in dataset.synthetic_defect_ground_truth:
        collection = label["collection_name"]
        document = by_id.get(collection, {}).get(str(label["document_id"]))
        if document is None:
            issues.append(f"Missing labeled document {collection}/{label['document_id']}")
            continue
        defect_type = label["defect_type"]

        if defect_type == "missing_value":
            valid = label["field_path"] not in document
        elif defect_type == "naming_inconsistency":
            actual = document.get(label["field_path"])
            expected = label["expected_value"]
            valid = actual != expected and str(actual).casefold() == str(expected).casefold()
        elif defect_type == "duplicate_record":
            original = by_id["processor_catalog"].get(
                str(label["related_document_id"])
            )
            valid = (
                original is not None
                and {key: value for key, value in document.items() if key != "_id"}
                == {key: value for key, value in original.items() if key != "_id"}
            )
        elif defect_type == "invalid_data_type":
            valid = isinstance(document.get(label["field_path"]), str)
        elif defect_type == "configuration_mismatch":
            parent = by_id["benchmark_executions"].get(
                str(document["benchmark_execution_id"])
            )
            run_count = parent["run_configs"]["number_of_runs"] if parent else 0
            valid = parent is not None and not (
                0 <= document["run_index"] < run_count
            )
        elif defect_type == "performance_anomaly":
            metric_name = label["field_path"].rsplit(".", 1)[-1]
            actual = document["instance_data"][0]["metrics_info"].get(metric_name)
            valid = actual == label["expected_value"]
        elif defect_type == "missing_iteration":
            child_count = sum(
                str(child["benchmark_execution_id"]) == str(document["_id"])
                for child in dataset.benchmark_iterations
            )
            valid = document["run_configs"]["no_of_iterations"] > child_count
        elif defect_type == "broken_reference":
            valid = str(document["benchmark_execution_id"]) not in execution_ids
        else:
            issues.append(f"Unknown defect label: {defect_type}")
            continue

        if not valid:
            issues.append(
                f"Ground-truth label does not match {collection}/{document['_id']} "
                f"({defect_type})"
            )

    return issues


def verify_relationships(dataset: GeneratedDataset) -> list[str]:
    issues: list[str] = []
    execution_by_id = {
        str(document["_id"]): document
        for document in dataset.benchmark_executions
    }
    iteration_by_id = {
        str(document["_id"]): document
        for document in dataset.benchmark_iterations
    }
    profiles_by_id = {
        str(document["_id"]): document
        for document in dataset.platform_profiles
    }
    broken_profile_ids = {
        str(label["document_id"])
        for label in dataset.synthetic_defect_ground_truth
        if label["defect_type"] == "broken_reference"
    }

    for iteration in dataset.benchmark_iterations:
        if str(iteration["benchmark_execution_id"]) not in execution_by_id:
            issues.append(f"Iteration {iteration['_id']} has no execution")

    for execution in dataset.benchmark_executions:
        expected_children = {
            str(child["_id"])
            for child in dataset.benchmark_iterations
            if child["benchmark_execution_id"] == execution["_id"]
        }
        embedded_children = {
            str(reference["iteration_id"])
            for result in execution["result_info"]
            for run in result["runs"]
            for reference in run["iterations"]
        }
        if embedded_children != expected_children:
            issues.append(
                f"Execution {execution['_id']} embedded iteration IDs do not match children"
            )

        for result in execution["result_info"]:
            for run in result["runs"]:
                for reference in run["iterations"]:
                    child = iteration_by_id.get(str(reference["iteration_id"]))
                    if child is None or child["benchmark_execution_id"] != execution["_id"]:
                        issues.append(
                            f"Execution {execution['_id']} embeds an invalid iteration reference"
                        )

    for profile in dataset.platform_profiles:
        parent_exists = str(profile["benchmark_execution_id"]) in execution_by_id
        if str(profile["_id"]) in broken_profile_ids:
            if parent_exists:
                issues.append(f"Labeled broken profile {profile['_id']} has a valid parent")
        elif not parent_exists:
            issues.append(f"Platform profile {profile['_id']} has no execution")

    for execution in dataset.benchmark_executions:
        profile_id = str(execution["host_platform_profiler_id"])
        profile = profiles_by_id.get(profile_id)
        if profile is None:
            issues.append(f"Execution {execution['_id']} has no referenced platform profile")

    return issues


def verify_aggregations(dataset: GeneratedDataset) -> list[str]:
    issues: list[str] = []
    iterations_by_parent: dict[ObjectId, list[dict[str, Any]]] = {}
    for iteration in dataset.benchmark_iterations:
        iterations_by_parent.setdefault(
            iteration["benchmark_execution_id"], []
        ).append(iteration)

    for execution in dataset.benchmark_executions:
        children = iterations_by_parent.get(execution["_id"], [])
        for aggregate in execution.get("execution_agg", []):
            metric_name = aggregate["metric_name"]
            values = [
                child["instance_data"][0]["metrics_info"][metric_name]
                for child in children
                if metric_name in child["instance_data"][0]["metrics_info"]
            ]
            if not values:
                issues.append(
                    f"Execution {execution['_id']} has no child values for {metric_name}"
                )
                continue
            ordered_values = sorted(values)
            expected = {
                "sum": round(sum(values), 3),
                "average": round(sum(values) / len(values), 3),
                "median": round(ordered_values[len(ordered_values) // 2], 3),
            }
            if any(
                abs(aggregate.get(field, 0) - value) > 0.001
                for field, value in expected.items()
            ):
                issues.append(
                    f"Execution {execution['_id']} aggregate {metric_name} "
                    "does not match its iteration metrics"
                )

    return issues
