"""
自动化校验脚本：检查 notebooks/ 下所有 .ipynb 文件的 JSON 结构、NBFormat 规范以及全部 Python 代码单元格的 AST 语法。
"""
import ast
import json
import sys
from pathlib import Path


def strip_colab_magics(source: str) -> str:
    """将 Colab 专属的 !pip / %matplotlib 等魔法命令替换为空行，以便用标准 ast.parse 检查纯 Python 语法。"""
    cleaned_lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned_lines.append("# " + line)
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def validate_notebook(nb_path: Path) -> list[str]:
    errors = []
    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{nb_path.name}: JSON 解析失败 -> {exc}"]

    if data.get("nbformat") != 4:
        errors.append(f"{nb_path.name}: nbformat 应为 4，实际为 {data.get('nbformat')}")

    cells = data.get("cells", [])
    if len(cells) < 5:
        errors.append(f"{nb_path.name}: 单元格数量过少 ({len(cells)} 个)")

    code_cell_count = 0
    md_cell_count = 0

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        if ctype not in ("markdown", "code"):
            errors.append(f"{nb_path.name} [Cell {idx}]: 未知 cell_type '{ctype}'")
            continue

        source = cell.get("source", [])
        if isinstance(source, list):
            src_text = "".join(source)
        elif isinstance(source, str):
            src_text = source
        else:
            errors.append(f"{nb_path.name} [Cell {idx}]: source 类型非法")
            continue

        if not src_text.strip():
            errors.append(f"{nb_path.name} [Cell {idx}]: 存在空白单元格")

        if ctype == "markdown":
            md_cell_count += 1
        elif ctype == "code":
            code_cell_count += 1
            if "outputs" not in cell or "execution_count" not in cell:
                errors.append(f"{nb_path.name} [Cell {idx}]: code 单元格缺少 outputs 或 execution_count 字段")
            cleaned = strip_colab_magics(src_text)
            try:
                ast.parse(cleaned, filename=f"{nb_path.name}#cell_{idx}")
            except SyntaxError as syn_err:
                errors.append(
                    f"{nb_path.name} [Cell {idx}]: Python 语法错误 (第 {syn_err.lineno} 行): {syn_err.msg} -> {syn_err.text}"
                )

    if code_cell_count < 3 or md_cell_count < 3:
        errors.append(
            f"{nb_path.name}: 代码格({code_cell_count})或文档格({md_cell_count})数量不足，需保证图文并茂与充足实操"
        )

    return errors


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    nb_dir = root / "notebooks"
    md_dir = root / "docs"

    expected_mds = [
        "00_colab_pro_guide.md",
        "01_python_and_tensor_intuition.md",
        "02_neural_networks_and_embeddings.md",
        "03_self_attention_deep_dive.md",
        "04_transformer_architecture_and_families.md",
        "05_build_nanogpt_from_scratch.md",
        "06_modern_llm_and_huggingface.md",
        "07_lora_finetuning_guide.md",
        "08_rag_application_architecture.md",
    ]
    expected_nbs = [
        "01_Python_Tensor_CPU_vs_GPU.ipynb",
        "02_Tokenizer_and_Embedding_Lab.ipynb",
        "03_Self_Attention_From_Scratch.ipynb",
        "04_Transformer_Block_and_Architecture_Tour.ipynb",
        "05_Train_Your_First_MiniGPT_T4.ipynb",
        "06_Modern_LLM_Inference_and_FlashAttention.ipynb",
        "07_LoRA_FineTuning_LLM_L4_A100.ipynb",
        "08_Build_RAG_System_GPU.ipynb",
    ]

    all_errors = []
    for md_name in expected_mds:
        p = md_dir / md_name
        if not p.exists():
            all_errors.append(f"缺少讲义文件: docs/{md_name}")
        elif p.stat().st_size < 1500:
            all_errors.append(f"讲义文件过短 (<1500 bytes): docs/{md_name}")

    for nb_name in expected_nbs:
        p = nb_dir / nb_name
        if not p.exists():
            all_errors.append(f"缺少实验本文件: notebooks/{nb_name}")
        else:
            all_errors.extend(validate_notebook(p))

    if all_errors:
        print("❌ 校验发现以下问题：")
        for err in all_errors:
            print("  -", err)
        return 1

    print(f"✅ 全部 {len(expected_mds)} 篇讲义与 {len(expected_nbs)} 个 Colab Notebook 校验完美通过！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
