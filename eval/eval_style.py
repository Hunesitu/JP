import argparse
from transformers import pipeline
import torch
from torch.nn import functional as F
import os
import json
import pandas as pd


def init_classifier(path):
    return pipeline('image-classification', model=path)


def style_eval(classifier, img):
    results = classifier(img, top_k=20)

    scores = torch.tensor([r["score"] for r in results])

    probs = F.softmax(scores, dim=0)

    for i, r in enumerate(results):
        r["score"] = probs[i].item()
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return results


def main(check_path, classifier_path, target_label, output_path):
    print(f"Initializing classifier from: {classifier_path}")
    classifier = init_classifier(classifier_path)

    print(f"Loading images from: {check_path}")
    imgs = os.listdir(check_path)

    result = []
    for img in imgs:
        topK = style_eval(classifier, os.path.join(check_path, img))
        result.append(topK)

    data = []
    for res in result:
        top_labels = [r['label'] for r in res[:10]]
        # 保存实际标签名称
        labels_row = top_labels[:10]
        # 追加目标标签的得分
        target_score = res[top_labels.index(target_label)]['score'] if target_label in top_labels else 0.0
        labels_row.append(target_score)
        data.append(labels_row)

    columns = ["top-1", "top-2", "top-3", "top-4", "top-5", "top-6", "top-7", "top-8", "top-9", "top-10",
               target_label]
    df = pd.DataFrame(data, columns=columns)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")

    # 统计每个 Top-K 的准确率
    topk_accuracies = {}
    for k in range(1, 11):
        topk_accuracy = (df[[f'top-{i}' for i in range(1, k+1)]].apply(lambda x: target_label in x.values, axis=1)).sum() / len(df) * 100 if len(df) > 0 else 0
        topk_accuracies[k] = topk_accuracy

    # 统计每个类别出现的次数
    all_labels = []
    for col in [f'top-{i}' for i in range(1, 11)]:
        all_labels.extend(df[col].tolist())
    label_counts = pd.Series(all_labels).value_counts()

    print("\n===== Label Distribution (Top-10) =====")
    print(label_counts.head(10).to_string())
    print("========================================")

    avg_score = df[target_label].mean() if len(df) > 0 else 0

    print("\n===== Style Classification Summary =====")
    print(f"Total images evaluated: {len(df)}")
    print(f"Target label: {target_label}")
    print("\nTop-K Accuracy:")
    for k in range(1, 11):
        print(f"  Top-{k:2d}: {topk_accuracies[k]:.2f}%")
    print(f"\nAverage {target_label} score: {avg_score:.4f}")
    print("========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Style classification evaluation")
    parser.add_argument("--check_path", type=str, required=True,
                        help="Path to generated images directory")
    parser.add_argument("--classifier_path", type=str, required=True,
                        help="Path to style classifier model")
    parser.add_argument("--target_label", type=str, default="vincent-van-gogh",
                        help="Target style label to evaluate (e.g., 'vincent-van-gogh')")
    parser.add_argument("--output_path", type=str, default="result.csv",
                        help="Path to save evaluation results CSV")

    args = parser.parse_args()

    main(
        check_path=args.check_path,
        classifier_path=args.classifier_path,
        target_label=args.target_label,
        output_path=args.output_path
    )
