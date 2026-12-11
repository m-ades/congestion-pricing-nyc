import json
import tarfile

import package_archive as pa


def _run(folder, settings):
    folder.mkdir(parents=True)
    (folder / "run_settings.json").write_text(json.dumps(settings))
    (folder / "manifest.json").write_text("{}")
    (folder / "raw").mkdir()
    (folder / "raw" / "a.csv").write_text("x\n1\n")
    (folder / "raw" / "b.csv.part").write_text("unfinished")
    return folder


def test_archives_are_reproducible_and_unpack_under_data(tmp_path):
    item = pa._folder_input("od", _run(tmp_path / "data" / "frozen_od" / "20261211T025609Z", {"years": [2026]}))
    first, second = tmp_path / "one.tar.gz", tmp_path / "two.tar.gz"
    pa._tar(item["files"], item["base"], first)
    pa._tar(item["files"], item["base"], second)
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as archive:
        names = archive.getnames()
        assert all(m.mtime == 0 and m.uid == 0 and m.uname == "" for m in archive.getmembers())
    assert names == ["frozen_od/20261211T025609Z/manifest.json", "frozen_od/20261211T025609Z/raw/a.csv",
                     "frozen_od/20261211T025609Z/run_settings.json"]


def test_deposit_readme_names_every_public_archive(tmp_path):
    data = tmp_path / "data"
    subway = pa._folder_input("subway", _run(data / "frozen" / "s", {"start_inclusive": "2022-01-01",
                                                                      "end_exclusive": "2026-12-03"}))
    reference = pa._folder_input("reference", _run(data / "reference" / "r", {}))
    od_years = pa._folder_input("od", _run(data / "frozen_od" / "o1", {
        "years": [2024, 2025, 2023], "months": list(range(1, 13)),
        "datasets": {"2023": "uhf3-t34z", "2024": "jsu2-fbtj", "2025": "y2qv-fytt"}}))
    od_2026 = pa._folder_input("od", _run(data / "frozen_od" / "o2", {
        "years": [2026], "months": list(range(1, 11)), "datasets": {"2026": "28vm-gjqr"}}))
    bus = pa._folder_input("bus", _run(data / "frozen_bus" / "b", {"dataset_id": "fvdm-uavx",
                                                                    "months": ["2024-01", "2026-10"]}))
    covariates = {"kind": "covariates", "name": "cpn_covariates_20261210T154354Z.tar.gz"}
    text = pa._deposit_readme("v1.1.0", [subway, reference, od_years, od_2026, bus, covariates], [])
    for item in (subway, reference, od_years, od_2026, bus, covariates):
        assert f"`{item['name']}`" in text
    assert "2023 `uhf3-t34z`, 2024 `jsu2-fbtj`, 2025 `y2qv-fytt`), 2023 to 2025," in text
    assert "(2026 `28vm-gjqr`), January 2026 to October 2026," in text
    assert "January 2024 to October 2026" in text and "2022-01-01 to 2026-12-02" in text
