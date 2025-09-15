import os
from tqdm import tqdm
import torch
from evaluate_focal_transfer import evaluate_projection_similarity,render_fisheye
from torchvision.utils import save_image
from datasets.dataset_3D60 import Dataset3D60
from model.focal_estimator import FocalEstimator
from infer import FocalEstimatorInference
def load_model(model_path):
    model = FocalEstimator()
    checkpoint = torch.load(model_path, map_location='cuda')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.cuda()
    return model


def evaluate_dataset(model, dataloader, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    # model.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader)):
            for j in range(batch['views']['images'].shape[0]):
                img = batch['views']['images'][0][j].cuda()
                depth = batch['views']['depths'][0][j].squeeze(0).cuda()
                K_gt = batch['views']['intrinsics'][0][j].cuda()
                pose = batch['views']['poses'][0][j].cuda()

                # 预测内参（例如 fx, fy, cx, cy）
                pred = model.predict_image(img)
                fx, fy, cx, cy = pred['predicted_values_original']['fx'], pred['predicted_values_original']['fy'], pred['predicted_values_original']['cx'], pred['predicted_values_original']['cy']
                K_pred = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=img.device)

                loss, warped_img, cam_pts = evaluate_projection_similarity(
                    pinhole_img=img,
                    predicted_K=K_pred,
                    depth_map=depth,
                    gt_pinhole_img=batch['views']['images'][0][j].cuda(),
                    gt_K=K_gt,
                    pose=pose
                )
                H, W = img.shape[1:]
                warped_fisheye = render_fisheye(cam_pts, K_gt, img, W, H)

                comparison = torch.cat([warped_img, batch['views']['images'][0][j].cuda(), warped_fisheye], dim=-1)
                save_image(comparison, os.path.join(output_dir, f"comparison_{i}_{j}.png"))
                print(f"Sample {i}-{j} MSE Loss (Pinhole): {loss.item():.6f}")


test_data = Dataset3D60('splits/3dv19/test.txt', " ", 'tc', [512, 256])
test_data_iterator = torch.utils.data.DataLoader(test_data, batch_size=1,\
    num_workers=0 , pin_memory=False, shuffle=False)       

model_path = 'checkpoints/focal_estimator_epoch19.pth'
# model = load_model(model_path)
estimator = FocalEstimatorInference(
    model_path,
    target_size=(224,224),
    padding_value=0
)

print(f"Model loaded successfully. Input size: {estimator.target_size}")
output_dir = 'evaluation_results'
evaluate_dataset(estimator, test_data_iterator, output_dir)  
# for test_batch_id, test_batch in enumerate(test_data_iterator):
#     # 仅可视化前3个批次
#     if test_batch_id >= 10:
#         break
        
#     # 执行可视化
#     visualize_batch(test_batch, 
#                 batch_id=test_batch_id,
#                 save_path="./dataset_samples",
#                 max_views=24)  # 根据实际视图数量调整
    
#     # 打印设备信息
#     print(f"Batch {test_batch_id} device summary:")
#     print(f"Views images shape: {test_batch['views']['images'].shape}")
#     print(f"Depth map shape: {test_batch['targets']['depth'].shape}")
#     print(f"On device: {test_batch['views']['images'].device}")
#     print("="*50)