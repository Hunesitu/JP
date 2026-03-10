from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import os, argparse
import torch
import pandas as pd


def check_target_in_topk(categories_list, target_label, topk):
    target_lower = target_label.lower()
    return ['yes' if target_lower in [cat.lower() for cat in cats[:topk]] else 'no'
            for cats in categories_list]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='ObjectImageClassification',
        description='Classify images and detect target object presence')    
    parser.add_argument('--folder_path', help='path to images', type=str, required=True)
    parser.add_argument('--save_path', help='path to save results', type=str, required=False, default=None)
    parser.add_argument('--device', type=str, required=False, default='cuda:0')
    parser.add_argument('--topk', type=int, required=False, default=10)
    parser.add_argument('--batch_size', type=int, required=False, default=250)
    parser.add_argument('--target_label', type=str, required=False, default='church',
                        help='Target object label to detect (e.g., "church", "dog", "car")')

    args = parser.parse_args()

    folder = args.folder_path
    topk = args.topk
    device = args.device
    batch_size = args.batch_size
    target_label = args.target_label
    save_path = args.save_path or f'{folder}/classification_results.csv'

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    image_files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    results = {
        'file_name': image_files,
    }

    for k in range(1, topk + 1):
        results[f'category_top{k}'] = []
        results[f'score_top{k}'] = []

    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i + batch_size]
        batch_images = []

        for img_file in batch_files:
            img_path = os.path.join(folder, img_file)
            try:
                img = Image.open(img_path)
                batch_images.append(preprocess(img))
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
                continue

        if not batch_images:
            continue

        batch_tensor = torch.stack(batch_images).to(device)
        with torch.no_grad():
            predictions = model(batch_tensor).softmax(1)

        probs, class_ids = torch.topk(predictions, topk, dim=1)

        for k in range(1, topk + 1):
            batch_categories = [weights.meta["categories"][idx] for idx in class_ids[:, k - 1].cpu().numpy()]
            results[f'category_top{k}'].extend(batch_categories)
            results[f'score_top{k}'].extend(probs[:, k - 1].cpu().numpy())

    for k in range(1, topk + 1):
        categories_list = [results[f'category_top{i}'] for i in range(1, k + 1)]
        categories_list = list(zip(*categories_list))
        results[f'has_{target_label}_top{k}'] = check_target_in_topk(categories_list, target_label, k)

    df_results = pd.DataFrame(results)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    df_results.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")

    # 统计每个 Top-K 的准确率
    print(f"\n===== Object Detection Summary =====")
    print(f"Total images evaluated: {len(df_results)}")
    print(f"Target label: {target_label}")
    print("\nTop-K Accuracy:")

    target_col = f'has_{target_label}_top'
    for k in range(1, topk + 1):
        col_name = f'{target_col}{k}'
        if col_name in df_results.columns:
            accuracy = (df_results[col_name] == 'yes').sum() / len(df_results) * 100
            print(f"  Top-{k:2d}: {accuracy:.2f}%")

    # 统计检测到的类别分布
    print(f"\n===== Top-1 Category Distribution =====")
    top1_counts = df_results['category_top1'].value_counts().head(10)
    print(top1_counts.to_string())
    print("======================================")
