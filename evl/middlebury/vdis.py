import numpy as np
import matplotlib.pyplot as plt
import imageio

def read_pfm(filename):
    with open(filename, 'rb') as f:
        header = f.readline().rstrip()
        if header == b'PF':
            color = True
        elif header == b'Pf':
            color = False
        else:
            raise Exception('Not a PFM file.')

        dims = f.readline().decode('ascii')
        while dims.startswith('#'):
            dims = f.readline().decode('ascii')
        width, height = map(int, dims.strip().split())
        scale = float(f.readline().decode('ascii').strip())
        data = np.fromfile(f, '<f' if scale < 0 else '>f')
        shape = (height, width, 3) if color else (height, width)
        return np.reshape(data, shape)[::-1, :]

# 路径
pred_path = '/home/chen/projects/master/evl/middlebury/MiddEval3inputdata/trainingF/Adirondack/disp0_standard.pfm'
gt_path   = '/home/chen/projects/master/evl/middlebury/MiddEval3inputdata/trainingF/Adirondack/disp0GT.pfm'

# 读取
disp_pred = read_pfm(pred_path)
disp_gt = read_pfm(gt_path)

print(f"✅ disp_pred: shape={disp_pred.shape}, min={disp_pred.min():.2f}, max={disp_pred.max():.2f}")
print(f"✅ disp_gt:   shape={disp_gt.shape}, min={disp_gt.min():.2f}, max={disp_gt.max():.2f}")

# 如果 GT 异常大，除以 scale
if disp_gt.max() > 1000:
    print("⚠️  GT disparity is too large, dividing by 256.0")
    disp_gt = disp_gt / 256.0

# 计算误差
disp_err = np.abs(disp_pred - disp_gt)
disp_err = np.clip(disp_err, 0, 100)  # 防止极端值影响可视化

# 可视化
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title("Predicted Disparity")
plt.imshow(disp_pred, cmap='jet')
plt.colorbar()

plt.subplot(1, 3, 2)
plt.title("Ground Truth Disparity")
plt.imshow(disp_gt, cmap='jet')
plt.colorbar()

plt.subplot(1, 3, 3)
plt.title("Absolute Error |pred - gt|")
plt.imshow(disp_err, cmap='hot')
plt.colorbar()

plt.tight_layout()
plt.savefig("compare_disp_fixed.png")
print("✅ 图像已保存: compare_disp_fixed.png")
plt.show()
