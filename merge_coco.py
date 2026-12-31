"""Merge several PoseAnything/COCO keypoint JSONs into one.

Use it to combine the 4-character cartoon set with the Tom & Jerry set (and any
future character) into a single dataset for training / leave-one-character-out.

  * categories are unioned BY NAME onto a canonical order, so a character keeps
    ONE stable id no matter which file it came from (tom=1, jerry=2, ...);
  * image_id and annotation_id are re-indexed to avoid collisions;
  * duplicate file_names across inputs are detected and reported.

Usage:
  python merge_coco.py --out data/merged/coco_train.json \
      data/cartoon_yolo/coco_train.json /path/to/tom_jerry/coco_train.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict

# canonical character -> id (must match your data.yaml order + cat_offset=1).
CANONICAL = {
    "tom": 1, "jerry": 2,
    "bugs_bunny": 3, "pink_panther": 4, "sylvester": 5, "mickey_mouse": 6, "mickey": 6,
    "goofy": 7, "minnie": 8,
    "platypus": 9, "crocodile": 10, "wolf": 11,
    "gumball": 13,
}


def _file_names(path):
    """The file_names a COCO json mentions, for use as an exclusion list."""
    d = json.load(open(path, encoding="utf-8"))
    return {im["file_name"] for im in d["images"]}


def merge(inputs, out_path, max_per_cat=None, seed=0, rank_by=None,
          exclude_images=(), exclude_category=()):
    # Everything below is keyed by the CANONICAL ID, never by a category name.
    # Names are aliases -- CANONICAL maps both "mickey_mouse" and "mickey" to 6,
    # and the inputs disagree about which to use (the old mixed file says
    # mickey_mouse, data/coco_mickey.json says mickey). Keying by name let the
    # same character count as two, which emitted two categories with id 6 in the
    # uncapped path and crashed with KeyError in the capped one, because the
    # post-cap recount used a different alias than the metadata lookup.
    categories, seen_files = [], {}
    images, annotations = [], []
    next_img_id, next_ann_id = 1, 1
    per_cat = Counter()          # canonical id -> annotation count

    # Images to keep out, by file_name. This is how the query set is held out:
    # a character's query frames must never reach training, and NOT adding
    # query.json to the inputs is not enough -- the frames also arrive through
    # the merged training json, where they may carry an annotation under another
    # category (the old mixed mickey_mouse set covers every Mickey and Minnie
    # frame under category 6). Dropping by file_name catches every route in.
    excluded = set()
    for path in exclude_images:
        excluded |= _file_names(path)
    if excluded:
        print(f"  [holdout] {len(excluded)} file_names excluded from the merge")

    exclude_category = set(exclude_category)
    dropped_cat = Counter()
    skipped_imgs = 0
    for path in inputs:
        d = json.load(open(path, encoding="utf-8"))
        local_id2name = {c["id"]: c["name"] for c in d["categories"]}

        img_remap = {}
        for im in d["images"]:
            fn = im["file_name"]
            if fn in excluded:
                skipped_imgs += 1
                continue
            if fn in seen_files:
                print(f"  ! duplicate file_name across inputs: {fn} (from {path})")
            seen_files[fn] = path
            new = dict(im)
            new["id"] = next_img_id
            img_remap[im["id"]] = next_img_id
            next_img_id += 1
            images.append(new)

        for an in d["annotations"]:
            if an["image_id"] not in img_remap:
                continue                       # its image was excluded above
            name = local_id2name[an["category_id"]]
            if name not in CANONICAL:
                print(f"  ! unknown category '{name}' skipped")
                continue
            cid = CANONICAL[name]
            if cid in exclude_category:
                dropped_cat[cid] += 1
                continue
            new = dict(an)
            new["id"] = next_ann_id
            new["image_id"] = img_remap[an["image_id"]]
            new["category_id"] = cid
            next_ann_id += 1
            annotations.append(new)
            per_cat[cid] += 1

    if skipped_imgs:
        print(f"  [holdout] dropped {skipped_imgs} image entries and their annotations")
    for cid, n in sorted(dropped_cat.items()):
        print(f"  [exclude-category] dropped {n} annotations of category {cid}")
    # An image whose only annotations were dropped is now unreferenced. Leaving
    # it in is not fatal, but it inflates the image count and makes a later
    # "images vs annotations" sanity check read wrong.
    if dropped_cat:
        used = {an["image_id"] for an in annotations}
        before = len(images)
        images = [im for im in images if im["id"] in used]
        if before != len(images):
            print(f"  [exclude-category] dropped {before - len(images)} images "
                  f"left with no annotations")

    # optional balancing: cap each category to at most max_per_cat annotations
    if max_per_cat:
        random.seed(seed)
        by_cat = defaultdict(list)
        for i, an in enumerate(annotations):
            by_cat[an["category_id"]].append(i)
        keep = set()
        for cat, idxs in by_cat.items():
            random.shuffle(idxs)
            # Rank before cutting. Two rules, in order:
            #
            #   1. A HAND label always outranks a pseudo-label. Without this the
            #      shuffle can discard the five support frames -- the only real
            #      labels the new character has, and the ones the whole episode
            #      sampler depends on -- in favour of the model's own guesses.
            #   2. Among pseudo-labels, prefer a higher `rank_by` field
            #      (generate_pseudo writes `pseudo_score`: 1.0 means the support
            #      subsets landed on the same pixel). Taking the clearest frames
            #      first is what makes a growing per-round cap a curriculum
            #      rather than just less data.
            #
            # The shuffle above still breaks ties, so behaviour without a score
            # field is exactly what it was.
            if rank_by:
                idxs.sort(key=lambda i: (annotations[i].get("is_pseudo", 0) == 0,
                                         annotations[i].get(rank_by, 0.0)),
                          reverse=True)
            keep.update(idxs[:max_per_cat])
        annotations = [an for i, an in enumerate(annotations) if i in keep]
        kept_imgs = {an["image_id"] for an in annotations}
        images = [im for im in images if im["id"] in kept_imgs]
        per_cat = Counter(an["category_id"] for an in annotations)
        print(f"  [balanced] capped each character to <= {max_per_cat} annotations"
              + (f", ranked by {rank_by}" if rank_by else ", sampled at random"))

    # Rebuild categories in canonical id order, reusing metadata from the inputs.
    # Keyed by id: an input may call category 6 "mickey_mouse" or "mickey", and
    # either one carries the same 21 keypoints and skeleton.
    meta_by_id = {}
    for path in inputs:
        d = json.load(open(path, encoding="utf-8"))
        for c in d["categories"]:
            if c["name"] in CANONICAL:
                meta_by_id.setdefault(CANONICAL[c["name"]], c)
    # only emit categories that actually have annotations (avoid empty-cat crash)
    for cid in sorted(per_cat):
        src = meta_by_id.get(cid)
        if src is None:
            raise SystemExit(
                f"category id {cid} has annotations but no input declares it in "
                f"'categories'. The graph decoder needs its skeleton, so this "
                f"cannot be filled in with a default.")
        categories.append({
            "id": cid, "name": src["name"],
            "supercategory": src.get("supercategory", "cartoon"),
            "keypoints": src.get("keypoints", []),
            "skeleton": src.get("skeleton", []),
        })

    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump({"images": images, "annotations": annotations,
               "categories": categories}, open(out_path, "w", encoding="utf-8"))

    name_by_id = {c["id"]: c["name"] for c in categories}
    print(f"[done] {out_path}")
    print(f"  images={len(images)}  annotations={len(annotations)}  "
          f"categories={len(categories)}")
    print("  category ids:", name_by_id)
    print("  instances per character:",
          {name_by_id[cid]: n for cid, n in sorted(per_cat.items())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-cat", type=int, default=None,
                    help="cap each character to at most N annotations (balancing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-by", default=None, metavar="FIELD",
                    help="when capping with --max-per-cat, keep hand labels first "
                         "and then the pseudo-labels with the highest FIELD "
                         "(e.g. pseudo_score) instead of a random sample")
    ap.add_argument("--exclude-images", action="append", default=[],
                    metavar="JSON",
                    help="drop every image this COCO json names, and its "
                         "annotations, from the merge. Pass the query split "
                         "here: query frames must not reach training by ANY "
                         "route, and leaving query.json out of the inputs does "
                         "not stop them arriving through another input that "
                         "annotates the same frame. Repeatable.")
    ap.add_argument("--exclude-category", action="append", type=int, default=[],
                    metavar="ID",
                    help="drop every annotation of this canonical category id, "
                         "from every input. Use it when REBUILDING the merged "
                         "training set to remove annotations that newer files "
                         "have superseded -- category 6 in this project still "
                         "holds the old mixed 'mickey_mouse' set, where Minnie "
                         "is labelled as Mickey, now replaced by mickey=6 and "
                         "minnie=8. Do NOT pass it in train_pseudo.sh: the "
                         "target character's support labels are that category.")
    ap.add_argument("inputs", nargs="+", help="COCO jsons to merge")
    a = ap.parse_args()
    merge(a.inputs, a.out, a.max_per_cat, a.seed, a.rank_by,
          a.exclude_images, a.exclude_category)
