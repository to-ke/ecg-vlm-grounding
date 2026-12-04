import json
import shutil

from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Split, Task
from pipeline.pools import SHARD_RECORDS, merge, pack_shard, patient_leaks, plan_shards, restore, shard_dir
from pipeline.splits import ManifestRow
from pipeline.tests.test_templates import context
from pipeline.templates import perception_samples
from pipeline.validate import validate_paths


def manifest(n: int = 1000) -> dict[str, ManifestRow]:
    rows = {}
    for i in range(1, n + 1):
        fold = i % 10 + 1
        split = Split.train if fold <= 8 else Split.val if fold == 9 else Split.test
        rows[f"{i:05d}"] = ManifestRow(str(i), fold, split, excluded=i % 7 == 0, exclusion_reason="x" if i % 7 == 0 else "")
    return rows


def test_shards_keep_excluded_records_out_of_train_and_cover_every_record_once():
    m = manifest()
    shards = plan_shards(m, {i: {} for i in range(1, 1001)}, seed=0)
    clean = [i for split, variant, ids in shards if variant == "clean" for i in ids]
    assert len(clean) == len(set(clean))
    assert all(not m[f"{i:05d}"].excluded for split, _, ids in shards if split is Split.train for i in ids)
    assert all(len(ids) <= SHARD_RECORDS for _, _, ids in shards)
    distorted = {i for _, variant, ids in shards if variant == "distorted" for i in ids}
    assert distorted <= set(clean)


def test_merge_splits_diagnosis_from_perception_and_keeps_images_resolvable(tmp_path):
    ctx = context(tmp_path)
    shard = shard_dir(tmp_path / "pools", Split.train, "clean", 0)
    image = shard / "images" / "rec.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (2200, 1700), "white").save(image)
    samples = [s.model_copy(update={"image": image_ref(image, shard)}) for s in perception_samples(ctx)]
    write_samples(samples, shard / "samples.jsonl")
    written = merge(tmp_path / "pools")
    diagnosis = written["train/diagnosis"].read_text(encoding="utf-8").splitlines()
    perception = written["train/perception"].read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["task"] for line in diagnosis} == {Task.diagnosis.value}
    assert len(diagnosis) + len(perception) == len(samples)
    assert json.loads(perception[0])["image"]["path"] == "clean/shard_000/images/rec.png"
    assert validate_paths(list(written.values())) == []


def test_patient_in_two_splits_is_reported(tmp_path):
    rows = [{"source": {"dataset": "ptbxl", "patient_id": "9", "split": s}} for s in ("train", "test")]
    path = tmp_path / "a.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert patient_leaks([path]) == ["patient 9 in ['test', 'train']"]


def test_finished_shard_round_trips_through_its_archive(tmp_path):
    root, dest = tmp_path / "pools", tmp_path / "drive"
    shard = shard_dir(root, Split.val, "distorted", 2)
    (shard / "images").mkdir(parents=True)
    (shard / "images" / "a.jpg").write_bytes(b"x")
    (shard / "done").write_text("{}")
    archive = pack_shard(root, shard, dest)
    assert archive.name == "val_distorted_shard_002.tar"
    shutil.rmtree(root)
    assert restore(root, dest) == [shard]
    assert (shard / "images" / "a.jpg").read_bytes() == b"x"
    assert restore(root, dest) == []
