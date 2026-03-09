import onnx
from pathlib import Path
from supertonic_tts.models.speech_generator import SpeechGenerator


def get_possible_names_logic(n):
    variants = [
        (".attn.", ".attention."),
        (".attention.", ".attn."),
        (".estimator.", ".predictor."),
        (".predictor.", ".estimator."),
    ]
    current_names = [n]
    for old, new in variants:
        next_names = []
        for name_variant in current_names:
            if old in name_variant:
                next_names.append(name_variant.replace(old, new))
        current_names.extend(next_names)
    current_names = list(set(current_names))
    final_names = []
    for name_variant in current_names:
        final_names.append(name_variant)
        if ".norm.norm." in name_variant:
            final_names.append(name_variant.replace(".norm.norm.", ".norm."))
        elif ".norm." in name_variant:
            final_names.append(name_variant.replace(".norm.", ".norm.norm."))

    final_with_net_fixes = []
    for fn in final_names:
        final_with_net_fixes.append(fn)
        if ".net." in fn:
            final_with_net_fixes.append(fn.replace(".net.", "."))

    return list(set(final_with_net_fixes))


def get_matched_names(onnx_path, model, prefix="", filter_prefix=None):
    onnx_model = onnx.load(str(onnx_path))
    onnx_inits = set(
        [i.name for i in onnx_model.graph.initializer if not i.name.startswith("/")]
    )

    state_dict = model.state_dict()
    matched_onnx_names = set()

    node_weight_map = {}
    for node in onnx_model.graph.node:
        if node.op_type in ["MatMul", "Conv"]:
            weight_name = node.input[1]
            if not weight_name.startswith("/"):
                clean_node_name = node.name.replace("/", ".").strip(".")
                for suffix in ["MatMul", "Conv"]:
                    if clean_node_name.endswith(f".{suffix}"):
                        clean_node_name = clean_node_name[: -(len(suffix) + 1)]
                node_weight_map[clean_node_name] = weight_name

    for name, param in state_dict.items():
        if filter_prefix and not name.startswith(filter_prefix):
            continue

        onnx_name = f"{prefix}{name}"
        variants = get_possible_names_logic(onnx_name)

        found = False
        for v in variants:
            if v in onnx_inits:
                matched_onnx_names.add(v)
                found = True
                break

        if not found:
            search_variants = []
            v_base = [onnx_name]
            if ".attn." in onnx_name:
                v_base.append(onnx_name.replace(".attn.", ".attention."))
            if ".attention." in onnx_name:
                v_base.append(onnx_name.replace(".attention.", ".attn."))
            if ".estimator." in onnx_name:
                v_base.append(onnx_name.replace(".estimator.", ".predictor."))
            if ".predictor." in onnx_name:
                v_base.append(onnx_name.replace(".predictor.", ".estimator."))

            for vb in v_base:
                s = vb
                if s.endswith(".weight"):
                    s = s[:-7]
                elif s.endswith(".bias"):
                    s = s[:-5]

                s = s.replace(".net.", ".").replace(".net", "")

                search_variants.append(s)
                if ".norm.norm" in s:
                    search_variants.append(s.replace(".norm.norm", ".norm"))

            for s in list(set(search_variants)):
                for p in ["", "tts.ttl.", "tts.dp.", "tts.ae.decoder."]:
                    s_strip = s
                    if s_strip.startswith(p):
                        s_strip = s_strip[len(p) :]
                    if s_strip in node_weight_map:
                        w_name = node_weight_map[s_strip]
                        if w_name in onnx_inits:
                            matched_onnx_names.add(w_name)
                            found = True
                            break
                    s_alt = s_strip.replace(".", "/")
                    for k, v_name in node_weight_map.items():
                        if s_alt in k.replace(".", "/"):
                            if v_name in onnx_inits:
                                matched_onnx_names.add(v_name)
                                found = True
                                break
                    if found:
                        break
                if found:
                    break
    return matched_onnx_names


def main():
    onnx_dir = Path("assets/onnx")
    model = SpeechGenerator.from_config(onnx_dir / "tts.json")

    files = [
        (
            "text_encoder.onnx",
            model.lat_encoder,
            "tts.ttl.",
            ["text_encoder.", "speech_prompted_text_encoder."],
        ),
        ("vector_estimator.onnx", model.lat_encoder, "tts.ttl.", ["vector_field."]),
        ("duration_predictor.onnx", model.dur_predictor, "tts.dp.", [None]),
    ]

    for fname, m, prefix, filters in files:
        onnx_path = onnx_dir / fname
        onnx_model = onnx.load(str(onnx_path))
        onnx_inits = set(
            [i.name for i in onnx_model.graph.initializer if not i.name.startswith("/")]
        )

        all_matched = set()
        for f_prefix in filters:
            all_matched.update(
                get_matched_names(onnx_path, m, prefix=prefix, filter_prefix=f_prefix)
            )

        unmatched = onnx_inits - all_matched
        print(f"--- {fname} ---")
        print(f"Total initializers: {len(onnx_inits)}")
        print(f"Matched: {len(all_matched)}")
        print(f"Unmatched: {len(unmatched)}")
        for u in sorted(list(unmatched))[:20]:
            print(f"  {u}")
        print()


if __name__ == "__main__":
    main()
