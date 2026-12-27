import numpy as np
import cv2
from tqdm import tqdm

def latent_match(latent, mask, skeleton=None):
    latent = latent.cpu().numpy().copy()
    latent_mask = mask.cpu().numpy().copy()
    mask = np.zeros(latent_mask.shape[2:], dtype=np.uint8)
    for i in range(latent_mask.shape[2]):
        for j in range(latent_mask.shape[3]):
            if np.array_equal(latent_mask[0, :, i, j], [0, 0, 0, 0]):  # 检测到空白处，标记为待修复区域
                mask[i, j] = 0
            else:
                mask[i, j] = 1
    case = Match(latent=latent, mask=mask, patch_size=3)  # choose 2 3 5 7
    return case.run()

def is_edge_pixel(surrounding_array):
    result = np.any(surrounding_array == 0)
    return result

class Match:
    # image图，mask图，待修复图rgb，patch大小
    def __init__(self, latent, mask, patch_size):
        self.latent = latent
        self.mask = mask
        self.patch_size = patch_size  # reference is 100*100 and the patch size is 5
        self.source_coords = []
        self.target_coords = []
        self.offset_map = np.zeros((*self.mask.shape[:2], 2), dtype='uint8')
        self.result = None

    def compute_distance(self, src_patch, dest_patch, src_patch_mask, src_i, src_j, dst_i, dst_j):
        if src_patch.shape != dest_patch.shape:
            raise ValueError("The dimensions of the patches do not match")
        #squared_diff_per_pixel = np.sum((src_patch - dest_patch) ** 2, axis=0)
        valid_pixels = (src_patch_mask == 0)
        num_valid_pixels = np.sum(valid_pixels)
        squared_diff_per_pixel = np.sum((src_patch - dest_patch) ** 2, axis=0)
        #return np.sum(squared_diff_per_pixel[valid_pixels]) / num_valid_pixels + ((dst_i - src_i) ** 2 + (dst_j - src_j) ** 2) ** 0.5
        return np.sum(squared_diff_per_pixel[valid_pixels]) / num_valid_pixels

    def whole_match(self, src_patch, src_i, src_j, src_patch_mask, fill_region):
        # 初始化距离数组
        _, _, rows, cols, = self.latent.shape
        _, src_patch_rows, src_patch_cols = src_patch.shape
        target_patch_start_index = []
        distance_map = np.full((rows, cols), np.inf)

        # 遍历所有候选块位置
        for i in range(rows - src_patch_rows):
            for j in range(cols - src_patch_cols):
                candidate_patch_mask = fill_region[i:i + src_patch_rows, j:j + src_patch_cols]
                if np.any(candidate_patch_mask == 1):
                    continue
                candidate_patch = self.latent[0, :, i:i + src_patch_rows, j:j + src_patch_cols]
                distance = self.compute_distance(src_patch, candidate_patch, src_patch_mask, src_i, src_j, i, j)
                distance_map[i, j] = distance
        # 其实可以弄成模板匹配的归一化互相在self.compute_distance中，这个归一化感觉没啥用
        # 归一化R(i,j)=和R(m,n)T(m-i,n-i)/sqrt(和R(m,n))sqrt(和T(m-i)(n-i))
        # 归一化
        valid_distances = distance_map[distance_map != np.inf]
        if len(valid_distances) > 0:
            min_distance = np.min(valid_distances)
            max_distance = np.max(valid_distances)
            if max_distance != min_distance:
                distance_map_normalized = (distance_map - min_distance) / (max_distance - min_distance)
            else:
                distance_map_normalized = np.zeros_like(distance_map)
        else:
            distance_map_normalized = np.zeros_like(distance_map)

        # 找到最小值位置
        mask = distance_map != np.inf
        if np.any(mask):
            valid_indices = np.argwhere(mask)
            min_idx = np.argmin(distance_map_normalized[mask])
            min_i, min_j = valid_indices[min_idx]
            target_patch_start_index = [min_i, min_j]
        return target_patch_start_index

    """
    def whole_match(self, src_patch, src_i, src_j, src_patch_mask, fill_region):
        _, _, rows, cols, = self.latent.shape
        _, src_patch_rows, src_patch_cols = src_patch.shape
        min = float('inf')
        target_patch_start_index = []

        for i in range(rows - src_patch_rows):
            for j in range(cols - src_patch_cols):
                candidate_patch = self.latent[0, :, i:i + src_patch_rows, j:j + src_patch_cols]
                candidate_patch_mask = fill_region[i:i + src_patch_rows, j:j + src_patch_cols]
                if np.any(candidate_patch_mask == 1):
                    continue
                distance = self.compute_distance(src_patch, candidate_patch, src_patch_mask, src_i, src_j, i, j)
                if distance < min:
                    min = distance
                    target_patch_start_index = [i, j]
        return target_patch_start_index
    """

    def run(self):
        size = (self.latent.shape[2], self.latent.shape[3])  # sz=(z1, z2)
        fill_region = 1 - self.mask
        source_mask = 1 - fill_region
        grad_value_x = np.zeros_like(np.transpose(self.latent[0, :, :, :], (1, 2, 0)), dtype=np.float64)
        grad_value_y = np.zeros_like(np.transpose(self.latent[0, :, :, :], (1, 2, 0)), dtype=np.float64)
        for i in range(self.latent.shape[1]):
            latent_slice = self.latent[0, i, :, :]
            temp_grad_y, temp_grad_x = np.gradient(latent_slice)
            grad_value_y[:, :, i] = temp_grad_y.copy()
            grad_value_x[:, :, i] = temp_grad_x.copy()
        grad_y = np.sum(grad_value_y, axis=2) / 4
        grad_x = np.sum(grad_value_x, axis=2) / 4
        illum_value_y = grad_x.copy()
        illum_value_x = -1 * grad_y.copy()

        Confidence = source_mask.astype(np.float64)
        Data = np.full(size, -0.1, dtype=np.float64)
        initial_nonzero = np.count_nonzero(fill_region)
        previous_processed = 0

        with tqdm(total=initial_nonzero, desc="Processing") as pbar:
            iteration = 0
            while np.any(fill_region == 1):
                dR = cv2.filter2D(fill_region, cv2.CV_64F, np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]]),
                                  borderType=cv2.BORDER_CONSTANT)
                mask_coords = np.where(dR > 0)

                mask_grad_y, mask_grad_x = np.gradient(1 - fill_region)
                mask_grad_y[np.where(~np.isfinite(mask_grad_y))] = 0
                mask_grad_x[np.where(~np.isfinite(mask_grad_x))] = 0

                max_priorities = -float('inf')
                inpaint_patch = []

                for edge_coords in list(zip(mask_coords[0], mask_coords[1])):
                    x, y, radius = edge_coords[0], edge_coords[1], self.patch_size // 2
                    l_rows, l_cols = max(0, x - radius - 1), max(0, y - radius - 1)
                    r_rows, r_cols = min(x + radius, size[0] - 1), min(y + radius, size[1] - 1)

                    content_area = [(x, y) for x in range(l_rows, r_rows + 1) for y in range(l_cols, r_cols + 1) if
                                    fill_region[x, y] != 1]
                    Confidence_sum = 0
                    for index in content_area:
                        Confidence_sum += Confidence[index[0], index[1]]
                    Confidence[x, y] = Confidence_sum / ((r_rows + 1 - l_rows) * (r_cols + 1 - l_cols))
                    Data[x, y] = abs(
                        illum_value_x[x, y] * mask_grad_x[x, y] + illum_value_y[x, y] * mask_grad_y[x, y]) / 255
                    priorities = Confidence[x, y] * Data[x, y]
                    if priorities > max_priorities:
                        max_priorities = priorities
                        inpaint_patch = [x, y]

                x, y, radius = inpaint_patch[0], inpaint_patch[1], self.patch_size // 2
                l_rows, l_cols = max(0, x - radius - 1), max(0, y - radius - 1)
                r_rows, r_cols = min(x + radius, size[0] - 1), min(y + radius, size[1] - 1)
                src_patch = self.latent[0, :, l_rows:r_rows + 1, l_cols:r_cols + 1]
                src_patch_mask = fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1]
                src_patch_rows, src_patch_cols, _ = src_patch.shape

                target_patch_index = self.whole_match(src_patch, x, y, src_patch_mask, fill_region)
                target_patch_index_x, target_patch_index_y = target_patch_index[0], target_patch_index[1]

                tofill_dist_in_patch = (np.where(fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1] == 1))
                tofill_idx_in_sourcepatch = (np.add(tofill_dist_in_patch[0], l_rows),
                                             np.add(tofill_dist_in_patch[1], l_cols))
                tofill_idx_in_targetpatch = (np.add(tofill_dist_in_patch[0], target_patch_index_x),
                                             np.add(tofill_dist_in_patch[1], target_patch_index_y))

                self.target_coords.append([[y, x] for x, y in zip(tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1])])
                self.source_coords.append([[y, x] for x, y in zip(tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1])])
                self.offset_map[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1], 0] = \
                    tofill_idx_in_targetpatch[0]
                self.offset_map[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1], 1] = \
                    tofill_idx_in_targetpatch[1]

                Confidence[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    Confidence)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
                grad_value_x[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    grad_value_x)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
                grad_value_y[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    grad_value_y)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
                illum_value_x[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    illum_value_x)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
                illum_value_y[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    illum_value_y)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]

                fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1] = 0

                self.latent[0, :, tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                    self.latent)[0, :,tofill_idx_in_targetpatch[0],tofill_idx_in_targetpatch[1]]

                iteration += 1
                current_nonzero = np.count_nonzero(fill_region)
                delta = (initial_nonzero - current_nonzero) - previous_processed

                if delta > 0:
                    pbar.update(delta)
                    previous_processed += delta
        print("=================iteration:"+str(iteration)+"==================")
        return self.offset_map, self.source_coords, self.target_coords
