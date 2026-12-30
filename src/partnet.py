
from pathlib import Path
import argparse
import json
import re
import numpy as np
def parse_obj(path):
    vertices = []
    triangles = []
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "v" and len(fields) >= 4:
                vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
            elif fields[0] == "f" and len(fields) >= 4:
                indices = []
                for item in fields[1:]:
                    index = int(item.split("/")[0])
                    index = index - 1 if index > 0 else len(vertices) + index
                    indices.append(index)
                for index in range(1, len(indices) - 1):
                    triangles.append([indices[0], indices[index], indices[index + 1]])
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"Empty or invalid OBJ: {path}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"Non-finite vertex coordinates in OBJ: {path}")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"Invalid face index in OBJ: {path}")
    return vertices, faces
def collect_objs(node):
    result = list(node.get("objs", []))
    for child in node.get("children", []):
        result.extend(collect_objs(child))
    return result
def find_part_nodes(nodes, target):
    target = target.strip().lower().replace("-", "_").replace(" ", "_")
    matches = {}
    def visit(node):
        for key in ("name", "text"):
            value = str(node.get(key, "")).strip().lower().replace("-", "_").replace(" ", "_")
            if value == target:
                matches[id(node)] = node
        for child in node.get("children", []):
            visit(child)
    for node in nodes:
        visit(node)
    return [(node, []) for node in matches.values()]
def merge_part_geometry(parts, included_ids, weld_tolerance=1e-7):
    vertex_chunks = []
    face_chunks = []
    vertex_offset = 0
    included_ids = set(included_ids)
    for part_id in sorted(included_ids):
        if part_id not in parts:
            raise ValueError(f"Missing OBJ geometry for part ID: {part_id}")
        vertices = parts[part_id]["vertices"]
        faces = parts[part_id]["faces"]
        vertex_chunks.append(vertices)
        face_chunks.append(faces + vertex_offset)
        vertex_offset += len(vertices)
    if not vertex_chunks or not face_chunks:
        raise ValueError("No geometry remains after part selection")
    vertices = np.concatenate(vertex_chunks, axis=0)
    faces = np.concatenate(face_chunks, axis=0)
    if weld_tolerance <= 0:
        raise ValueError("weld_tolerance must be positive")
    vertex_keys = np.round(vertices / weld_tolerance).astype(np.int64)
    _, first_indices, inverse = np.unique(vertex_keys, axis=0, return_index=True, return_inverse=True)
    vertices = vertices[first_indices]
    faces = inverse[faces]
    canonical_faces = np.sort(faces, axis=1)
    _, first_face_indices = np.unique(canonical_faces, axis=0, return_index=True)
    faces = faces[np.sort(first_face_indices)]
    used_vertices = np.unique(faces.reshape(-1))
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    vertices = vertices[used_vertices]
    faces = remap[faces]
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Merged geometry is empty")
    if not np.isfinite(vertices).all():
        raise ValueError("Merged geometry contains non-finite vertices")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Merged geometry contains invalid face indices")
    return vertices, faces
def write_obj(path, vertices, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for x, y, z in vertices:
            file.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for a, b, c in faces:
            file.write(f"f {a + 1} {b + 1} {c + 1}\n")
def normalize_part_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name).strip()).strip("_").lower()
def create_part_deletion(model_dir, target_part, out_dir):
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    hierarchy_path = model_dir / "result.json"
    objs_dir = model_dir / "objs"
    if not hierarchy_path.is_file():
        raise FileNotFoundError(hierarchy_path)
    if not objs_dir.is_dir():
        raise FileNotFoundError(objs_dir)
    hierarchy = json.loads(hierarchy_path.read_text(encoding="utf-8"))
    matches = find_part_nodes(hierarchy, target_part)
    if len(matches) != 1:
        names = [node.get("name", node.get("text", "")) for node, _ in matches]
        raise ValueError(f"Expected one exact part match for {target_part!r}, found {len(matches)}: {names}")
    target_node = matches[0][0]
    remove_ids = set(collect_objs(target_node))
    if not remove_ids:
        raise ValueError(f"Part {target_part!r} has no OBJ geometry assigned")
    parts = {}
    for obj_path in sorted(objs_dir.glob("*.obj")):
        vertices, faces = parse_obj(obj_path)
        parts[obj_path.stem] = {"vertices": vertices, "faces": faces}
    if not parts:
        raise FileNotFoundError(f"No OBJ files found in {objs_dir}")
    missing_ids = remove_ids - set(parts)
    if missing_ids:
        raise ValueError(f"Hierarchy references missing OBJ files: {sorted(missing_ids)}")
    all_ids = set(parts)
    kept_ids = all_ids - remove_ids
    if not kept_ids:
        raise ValueError("Deletion would remove all OBJ geometry")
    original_vertices, original_faces = merge_part_geometry(parts, all_ids)
    edited_vertices, edited_faces = merge_part_geometry(parts, kept_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = normalize_part_name(target_part)
    original_path = out_dir / "original.obj"
    edited_path = out_dir / f"remove_{safe_name}.obj"
    report_path = out_dir / "report.json"
    write_obj(original_path, original_vertices, original_faces)
    write_obj(edited_path, edited_vertices, edited_faces)
    report = {"model_id": model_dir.name, "target_part": target_part, "removed_obj_ids": sorted(remove_ids), "original_vertex_count": int(len(original_vertices)), "edited_vertex_count": int(len(edited_vertices)), "original_triangle_count": int(len(original_faces)), "edited_triangle_count": int(len(edited_faces)), "removed_triangle_count": int(len(original_faces) - len(edited_faces)), "original_mesh": str(original_path.resolve()), "edited_mesh": str(edited_path.resolve())}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--remove", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    create_part_deletion(args.model_dir, args.remove, args.out_dir)
if __name__ == "__main__":
    main()
