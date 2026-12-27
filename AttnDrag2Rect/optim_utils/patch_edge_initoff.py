import cv2
import numpy as np
import random
import math

# Constants representing different image states
BACK = 0  # Boundary search set as back
SEARCH = 100
HOLE = 255

def latent_match(latent, mask):
    Src = latent.cpu().numpy().copy()
    Latent_Mask = mask.cpu().numpy().copy()

    # 初始化Mask掩码图(灰度图，初始值0) 和 Search 图像,
    Mask = np.zeros(Src.shape[2:], dtype=np.uint8)  # 灰度图像
    Search = np.zeros_like(Src)  # 保持与原图相同的通道数，初始化为0


    for i in range(Mask.shape[0]):
        for j in range(Mask.shape[1]):
            if np.array_equal(Latent_Mask[0, :, i, j], [0, 0, 0, 0]):  # 检测到空白处，标记为待修复区域
                Mask[i, j] = HOLE
            else:
                Mask[i, j] = SEARCH  # 其他标记为搜寻空间

    # 将原图像的完好区域的具体像素赋给搜寻空间
    for i in range(Mask.shape[0]):
        for j in range(Mask.shape[1]):
            if Mask[i, j] == SEARCH:
                Search[:, :, i, j] = Src[:, :, i, j]
    # 理论上来说，这一部分对Mat类型的Search赋值是没有意义的，应该注释掉

    ps = 5  # 损像素修复窗口半径，即是patchsize（原程序预设为3）
    pyr = 1  # 金字塔的层数
    ann = 3  # 最低最近最邻域迭代次数 anniteration

    # 修复过程中，Mask0是修复的操作latent，把像素破损点处latent扩充为块
    Mask0 = Mask.copy()

    for i in range(Mask.shape[0]):
        for j in range(Mask.shape[1]):
            if Mask[i, j] == HOLE:  # 如果是破损像素
                e_s = ps  # 3*3（原程序预设为3*ps）
                # 让这个窗口不超越图像边界
                # x方向
                r_b = max(i - e_s // 2, 0)  # A? B:C 若A为真，取B，否则取C
                r_e = min(i + e_s // 2, Mask.shape[0] - 1)
                # y方向
                c_b = max(j - e_s // 2, 0)
                c_e = min(j + e_s // 2, Mask.shape[1] - 1)
                for k in range(r_b, r_e + 1):
                    for p in range(c_b, c_e + 1):
                        Mask0[k, p] = HOLE  # 没有加具体通道，默认全设置 patch.HOLE=255（白色）

    # 初始化搜索latent
    Search.fill(0)  # 将Search的值全部设置为0
    for i in range(Mask.shape[0]):
        for j in range(Mask.shape[1]):
            if Mask0[i, j] == SEARCH:
                Search[:, :, i, j] = Src[:, :, i, j]

    test = Patch(src=Src, mask=Mask, ps=ps, pyr=pyr, ann=ann)
    return test.run()

class Patch:
    def __init__(self, src, mask, ps, pyr, ann):
        random.seed()  # Python 会自动基于时间初始化随机数种子
        # 图像数据深拷贝
        self.src_latent = src.copy()
        self.dst_latent = src.copy()
        self.mask_img = mask.copy()
        # 用于存储映射关系的偏移图像（两通道分别存储x和y方向的偏移）
        self.offset_img = np.zeros((mask.shape[0], mask.shape[1], 2), dtype=np.float32)
        # 参数初始化
        self.patch_size = ps
        self.max_window = -1
        self.min_window = 7 * self.patch_size
        # 金字塔级数
        self.pyr_iteration = pyr
        # 最近邻搜索次数
        self.ann_iteration = ann
        # 随机衰减
        self.random_attenuation = 0.5
        self.search_row_ratio = 0.5  # 搜索时只在中心附近的区域进行搜索

    def init_mask(self, mask):
        # search部分分为：边缘的不可进入black区域和可进入search部分,为了不让搜索的框超出原图边缘
        mask2 = mask.copy()
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                if mask[i, j] == SEARCH:
                    mask_patch = self.get_mask_patch(mask, i, j)
                    if mask_patch.shape[0] * mask_patch.shape[1] != self.patch_size * self.patch_size:
                        mask2[i, j] = BACK
        return mask2

    def is_edge_point(self, surrounding_mask):
        result = np.any(surrounding_mask != SEARCH)
        #if result:
        #    print("1")
        #else:
        #    print("2")
        return result

    def init_off(self, mask):
        # 为方便起见，将所有的都附上，要求不能赋值到非搜索区域
        off = np.zeros((mask.shape[0], mask.shape[1], 2))  # 2维无符号32位精度浮点数
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                # 不考虑search区域，没有破损，他们的最佳偏移向量当然是0，自己
                if mask[i, j] == SEARCH:
                    off[i, j] = [0, 0]
                else:
                    #处理hole，采用随机偏置，先初始化2个偏置数r_col, r_row
                    r_col = random.randint(0, mask.shape[1] - 1) % mask.shape[1] # 产生随机数，主要是产生一个偏置的初始值
                    r_row = random.randint(0, mask.shape[0] - 1) % mask.shape[0]
                    # 边界检测
                    r_col = r_col if r_col + j < mask.shape[1] else r_col - mask.shape[1]
                    r_row = r_row if r_row + i < mask.shape[0] else r_row - mask.shape[0]
                    # 循环直到满足条件，确保随机生成的偏移量不会偏离搜索区域
                    edge_radius = 3
                    while not (
                            mask[r_row + i, r_col + j] == SEARCH and
                            self.is_edge_point(mask[r_row + i - edge_radius : r_row + i + edge_radius + 1,
                                               r_col + j - edge_radius : r_col + j + edge_radius + 1]) and
                            abs(r_row) < self.search_row_ratio * mask.shape[0]):
                        r_col = random.randint(0, mask.shape[1] - 1) % mask.shape[1]
                        r_row = random.randint(0, mask.shape[0] - 1) % mask.shape[0]
                        # 边界检测
                        r_col = r_col if r_col + j < mask.shape[1] else r_col - mask.shape[1]
                        r_row = r_row if r_row + i < mask.shape[0] else r_row - mask.shape[0]
                    # 赋偏移值
                    off[i, j] = [r_row, r_col]
        return off

    def distance(self, dst, src):
        distance = 0.0
        # 遍历每个像素
        for i in range(dst.shape[1]):
            for j in range(dst.shape[2]):
                for k in range(dst.shape[3]):
                    tem = src[:, i, j, k] - dst[:, i, j, k]  # 计算每个通道的差值
                    distance += tem * tem  # 差的平方累加
        return distance

    def get_patch(self, src, row, col):
        # 计算边界框的起始和结束位置，考虑图像边缘的情况
        row_begin = max(row - self.patch_size // 2, 0)
        row_end = min(row + self.patch_size // 2, src.shape[2] - 1)
        col_begin = max(col - self.patch_size // 2, 0)
        col_end = min(col + self.patch_size // 2, src.shape[3] - 1)
        # 提取并返回指定区域的图像
        return src[:, :, int(row_begin):int(row_end + 1), int(col_begin):int(col_end + 1)]

    def get_mask_patch(self, src, row, col):
        # 计算边界框的起始和结束位置，考虑图像边缘的情况
        row_begin = max(row - self.patch_size // 2, 0)
        row_end = min(row + self.patch_size // 2, src.shape[0] - 1)
        col_begin = max(col - self.patch_size // 2, 0)
        col_end = min(col + self.patch_size // 2, src.shape[1] - 1)
        # 提取并返回指定区域的图像
        return src[int(row_begin):int(row_end + 1), int(col_begin):int(col_end + 1)]

    def get_delta(self, sim, length):
        # Calculate delta value from similarity
        # 简单的拷贝，使得排序过程不改变sim
        dist = sim.copy()  # 使用numpy数组的copy方法来复制数组
        # 冒泡排序，最后的序列是：从大到小
        for i in range(length - 1):
            for j in range(length - 1 - i):
                if dist[j] > dist[j + 1]:
                    tmp = dist[j + 1]
                    dist[j + 1] = dist[j]
                    dist[j] = tmp
        # 返回排序后的数组的第75%位置的值
        return dist[int(length * 0.75)]

    def get_window_size(self, c, length):
        all_ele = [0.0, 0.0, 0.0, 0.0]
        # 计算b, g, r的平均值
        for i in range(length):
            for j in range(len(all_ele)):
                all_ele[j] += c[i][j]
        for j in range(len(all_ele)):
            all_ele[j] /= length
        delta = 0.0
        # 计算与平均值的差的平方和
        for i in range(length):
            for j in range(len(all_ele)):
                delta += (all_ele[j] - c[i][j]) ** 2
        return delta

    def get_meanshift(self, w, c, now_length, odd):
        # Get mean shift for pixel adjustment
        delta = self.get_window_size(c, now_length)
        iter = 1.0
        if odd % 2 == 0:
            centre = c[0]
        else:
            centre = c[now_length - 1]
        w1 = w
        c1 = c
        length1 = now_length
        while True:
            w2 = []
            c2 = []
            length2 = 0
            for i in range(length1):
                delta_judge = 0.0
                for j in range(len(centre)) :
                    delta_judge += (c1[i][j] - centre[j]) ** 2
                if delta_judge < iter * iter * delta:
                    w2.append(w1[i])
                    c2.append(c1[i])
                    length2 += 1
            if length2 == 0:
                break
            all_ele = [0.0, 0.0, 0.0, 0.0]
            for i in range(length2):
                for j in range(len(all_ele)):
                    all_ele[j] += c2[i][j] - centre[j]
            newcentre = []
            for j in range(len(all_ele)):
                all_ele[j] /= length2
                newcentre.append(all_ele[j] + centre[j])
            c1 = c2
            w1 = w2
            length1 = length2
            newcentre_judge = 0.0
            for i in range(len(newcentre)):
                newcentre_judge += (newcentre[i] - centre[i]) ** 2
            if (newcentre_judge< 1):
                break
            else:
                centre = newcentre
        allp = 0.0
        all_ele = [0.0, 0.0, 0.0, 0.0]
        for i in range(length1):
            allp += w1[i]
            for j in range(len(all_ele)):
                all_ele[j] += c1[i][j] * w1[i]
        all_return = [0.0, 0.0, 0.0, 0.0]
        try:
            for j in range(len(all_ele)):
                if not math.isnan(all_ele[j] / allp):
                    all_return[j] = all_ele[j] / allp
            return all_return
        except Exception as e:
            print("===================lenght1================")
            print(length1)
            return all_return

    #local repair
    def generate_pixel2(self, dst, src, mask, off, row, col):
        # Generate a new pixel for the destination image
        offset_row = int(off[row, col, 0])  # 获取偏移的行
        offset_col = int(off[row, col, 1])  # 获取偏移的列
        return src[:, :, row + offset_row, col + offset_col]

    def generate_image2(self, dst, src, mask, off):
        # Generate the entire image from patches
        for i in range(dst.shape[2]):  # Dst的行数
            for j in range(dst.shape[3]):  # Dst的列数
                if mask[i, j] == HOLE:  # 检查是否是待修复的像素
                    dst[:, :, i, j] = self.generate_pixel2(dst, src, mask, off, i, j)
        return dst

    #global repair
    def generate_pixel(self, dst, src, mask, off, row, col, odd):
        # Generate a pixel for the second method
        # 获取坐标（row,col）为中心的长度为 patchsize 的边界框
        DstSize = self.get_patch(dst, row, col)
        window_length = int(DstSize.shape[2]) * int(DstSize.shape[3])  # Patch中的元素个数
        # 初始化缓存数组
        a = np.zeros(window_length, dtype=np.float32)
        sim = np.zeros(window_length, dtype=np.float32)
        w = np.zeros(window_length, dtype=np.float32)
        c = np.zeros((window_length, DstSize.shape[1]))
        nowlength = 0
        # 确定比例系数
        ratio = math.sqrt(1.0 * dst.shape[2] ** 2 + 1.0 * dst.shape[3] ** 2) / 20 \
            if math.sqrt(1.0 * dst.shape[2] ** 2 + 1.0 * dst.shape[3] ** 2) > 20 else 1.0
        # 偶数次迭代，扫描右下的patch
        if odd % 2 == 0:
            for i in range(self.patch_size):
                for j in range(self.patch_size):
                    now_row = row - (self.patch_size // 2) + i
                    now_col = col - (self.patch_size // 2) + j
                    # 检查边界条件
                    if (now_row < self.patch_size // 2 or now_col < self.patch_size // 2
                            or now_row > dst.shape[2] - 1 - self.patch_size // 2
                            or now_col > dst.shape[3] - 1 - self.patch_size // 2
                            or mask[now_row, now_col] == BACK):
                        continue
                    # 传播
                    off = self.propagation(dst, src, mask, off, now_row, now_col, odd)
                    off = self.random_search(dst, src, mask, off, now_row, now_col)
                    patch_row = int(now_row + off[now_row, now_col, 0])
                    patch_col = int(now_col + off[now_row, now_col, 1])
                    # 提取更新后的块
                    DstPatch = self.get_patch(dst, now_row, now_col)
                    SrcPatch = self.get_patch(src, patch_row, patch_col)
                    c[nowlength] = SrcPatch[:, :, self.patch_size - 1 - i, self.patch_size - 1 - j]
                    # 根据距离计算a
                    a[nowlength] = math.sqrt(1.0 * (now_row - patch_row) ** 2 +
                                             1.0 * (now_col - patch_col) ** 2) / ratio
                    # 计算相似度
                    sim[nowlength] = self.distance(SrcPatch, DstPatch)
                    nowlength += 1
            delta = self.get_delta(sim, nowlength)

            if delta == 0:
                for i in range(nowlength):
                    sim[i] = math.exp(-sim[i])
                    a[i] = math.pow(1.3, -a[i])
                    w[i] = a[i] * sim[i]
            else:
                for i in range(nowlength):
                    sim[i] = math.exp(-sim[i] / (2 * delta))
                    a[i] = math.pow(1.3, -a[i])
                    w[i] = a[i] * sim[i]
        # 奇数次迭代，扫描左上的patch
        else:
            for i in range(self.patch_size - 1, -1, -1):
                for j in range(self.patch_size - 1, -1, -1):
                    now_row = row - (self.patch_size // 2) + i
                    now_col = col - (self.patch_size // 2) + j
                    if (now_row < self.patch_size // 2 or now_col < self.patch_size // 2
                            or now_row > dst.shape[2] - 1 - self.patch_size // 2
                            or now_col > dst.shape[3] - 1 - self.patch_size // 2
                            or mask[now_row, now_col] == BACK):
                        continue
                    off = self.propagation(dst, src, mask, off, now_row, now_col, odd)
                    off = self.random_search(dst, src, mask, off, now_row, now_col)
                    patch_row = int(now_row + off[now_row, now_col, 0])
                    patch_col = int(now_col + off[now_row, now_col, 1])
                    DstPatch = self.get_patch(dst, now_row, now_col)
                    SrcPatch = self.get_patch(src, patch_row, patch_col)
                    c[nowlength] = SrcPatch[:, :, self.patch_size - 1 - i, self.patch_size - 1 - j]
                    a[nowlength] = math.sqrt(1.0 * (now_row - patch_row) ** 2 +
                                             1.0 * (now_col - patch_col) ** 2) / ratio
                    sim[nowlength] = self.distance(SrcPatch, DstPatch)
                    nowlength += 1
            delta = self.get_delta(sim, nowlength)
            if delta == 0:
                for i in range(nowlength):
                    sim[i] = math.exp(-sim[i])
                    a[i] = math.pow(1.3, -a[i])
                    w[i] = a[i] * sim[i]
            else:
                for i in range(nowlength):
                    sim[i] = math.exp(-sim[i] / (2 * delta))
                    a[i] = math.pow(1.3, -a[i])
                    w[i] = a[i] * sim[i]
        # 返回最终的更新结果
        return self.get_meanshift(w, c, nowlength, odd)

    def generate_image(self, dst, src, mask, off, odd):
        # Generate the entire image using second method
        if odd % 2 == 1:
            for i in range(dst.shape[2]):
                for j in range(dst.shape[3]):
                    if mask[i, j] == HOLE:
                        dst[:, :, i, j] = self.generate_pixel(dst, src, mask, off, i, j, odd)
        else:
            for i in range(dst.shape[2] - 1, -1, -1):
                for j in range(dst.shape[3] - 1, -1, -1):
                    if mask[i, j] == HOLE:
                        dst[:, :, i, j] = self.generate_pixel(dst, src, mask, off, i, j, odd)
        return dst

    def get_min_patch2(self, dst, src1, src2):
        dist1 = self.distance(dst, src1)
        dist2 = self.distance(dst, src2)
        if dist1 < dist2:
            return 1
        else:
            return 2

    def random_search(self, dst, src, mask, off, row, col):
        DstPatch = self.get_patch(dst, row, col)  # 获取修复基准框，在框内操作
        attenuate = 0  # 迭代指数
        while True:
            # 获取随机参数，在 [-1;1] 间
            divcol = np.random.randint(0, 2000) / 1000.0 - 1.0
            divrow = np.random.randint(0, 2000) / 1000.0 - 1.0

            # 减小框大小的公式，𝑢_𝑖=𝑣_0+𝑤*𝛼^𝑖*𝑅_𝑖
            veccol = self.max_window * math.pow(self.random_attenuation, attenuate) * divcol
            vecrow = self.max_window * math.pow(self.random_attenuation, attenuate) * divrow
            length = math.sqrt(veccol ** 2 + vecrow ** 2)
            # 如果低于1个像素，没有意义，直接结束整个循环，对下一个像素处理
            if length < 1:
                break
            # 计算新的随机位置
            nowrow = int(row + off[row, col, 0] + vecrow)
            nowcol = int(col + off[row, col, 1] + veccol)
            edge_radius = 3
            # 判断随机搜索的patch不越界，在search内
            if (0 <= nowcol <= off.shape[1] - 1
                    and 0 <= nowrow <= off.shape[0] - 1
                    and mask[nowrow, nowcol] == SEARCH
                    and self.is_edge_point(mask[nowrow - edge_radius : nowrow + edge_radius + 1,
                                               nowcol- edge_radius : nowcol + edge_radius + 1])
                    and abs(nowrow - row) < self.search_row_ratio * mask.shape[0]):  # abs：绝对值
                # 取出原来的match块
                SrcPatch1 = self.get_patch(src, off[row, col, 0] + row, off[row, col, 1] + col)
                # 取出现在的随机match块
                SrcPatch2 = self.get_patch(src, nowrow, nowcol)
                # 对比相似性，找出最好的块
                location = self.get_min_patch2(DstPatch, SrcPatch1, SrcPatch2)
                # 结合最好的相似块给像素新的偏置值
                if location == 2:
                    off[row, col, 1] = nowcol - col
                    off[row, col, 0] = nowrow - row
                    break  # 找到最好的块后跳出循环
            # 迭代指数增加
            attenuate += 1
        # Perform random search for patch matching
        return off

    def get_min_patch1(self, dst, src1, src2, src3):
        dist1 = self.distance(dst, src1)
        dist2 = self.distance(dst, src2)
        dist3 = self.distance(dst, src3)
        if dist1 < dist2 :
            if dist1 < dist3 :
                return 1
            else:
                return 3
        elif dist2 < dist3 :
            return 2
        else :
            return 3

    def propagation(self, dst, src, mask, off, row, col, odd):
        DstPatch = self.get_patch(dst, row, col)
        if odd % 2 == 0:  # 偶数次迭代
            SrcPatch = self.get_patch(src, row + off[row, col, 0], col + off[row, col, 1])
            LSrcPatch = self.get_patch(src, row + off[row, col - 1, 0], col - 1 + off[row, col - 1, 1])
            USrcPatch = self.get_patch(src, row - 1 + off[row - 1, col, 0], col + off[row - 1, col, 1])
            location = self.get_min_patch1(DstPatch, SrcPatch, LSrcPatch, USrcPatch)
            if location == 2:
                off[row, col, 0] = off[row, col - 1, 0]
                off[row, col, 1] = off[row, col - 1, 1] - 1
            elif location == 3:
                off[row, col, 0] = off[row - 1, col, 0] - 1
                off[row, col, 1] = off[row - 1, col, 1]
        else:  # 奇数次迭代
            SrcPatch = self.get_patch(src, row + off[row, col, 0], col + off[row, col, 1])
            RSrcPatch = self.get_patch(src, row + off[row, col + 1, 0], col + 1 + off[row, col + 1, 1])
            DSrcPatch = self.get_patch(src, row + 1 + off[row + 1, col, 0], col + off[row + 1, col, 1])
            location = self.get_min_patch1(DstPatch, SrcPatch, RSrcPatch, DSrcPatch)
            if location == 2:
                off[row, col, 0] = off[row, col + 1, 0]
                off[row, col, 1] = off[row, col + 1, 1] + 1
            elif location == 3:
                off[row, col, 0] = off[row + 1, col, 0] + 1
                off[row, col, 1] = off[row + 1, col, 1]
        return off

    '''
    from numpy.lib.stride_tricks import sliding_window_view
    def pry_down_latent(self, src):
        # 定义高斯核
        kernel_1d = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
        
        n, c, h, w = src.shape
        src_2d = fsrc.reshape(-1, h, w)  # 合并N和C维度
        
        # 行卷积（沿宽度方向）
        padded_rows = np.pad(src_2d, ((0, 0), (0, 0), (2, 2)), mode='reflect')
        windows_rows = sliding_window_view(padded_rows, window_shape=5, axis=-1)
        convolved_rows = np.tensordot(windows_rows, kernel_1d, axes=([-1], [0]))
        
        # 列卷积（沿高度方向）
        padded_cols = np.pad(convolved_rows, ((0, 0), (2, 2), (0, 0)), mode='reflect')
        windows_cols = sliding_window_view(padded_cols, window_shape=5, axis=-2)
        convolved_cols = np.tensordot(windows_cols, kernel_1d, axes=([-1], [0]))
        
        # 降采样，取偶数索引
        downsampled = convolved_cols[:, ::2, ::2]
        
        # 恢复原始形状（N, C, H//2, W//2）
        new_h, new_w = downsampled.shape[1], downsampled.shape[2]
        return downsampled.reshape(n, c, new_h, new_w)
    '''

    def pyr_down_latent(self, src):
        batch_size, channels, height, width = src.shape
        out_l = np.zeros((batch_size, channels, (height + 1) // 2, (width + 1) // 2))

        # 对每个特征图进行降采样
        for b in range(batch_size):
            for c in range(channels):
                l_piece = src[b, c]
                blurred = cv2.GaussianBlur(l_piece, (5, 5), 0)
                out_l[b, c] = blurred[::2, ::2]  # 每隔一个像素取一个
        return out_l

    def pyr_down_mask(self, in_m):
        # 降采样后的行和列是上层的一半
        rows = (in_m.shape[0] + 1) // 2
        cols = (in_m.shape[1] + 1) // 2
        out_m = np.zeros((rows, cols), dtype=np.uint8)
        # 标记优先级：hole > back > search
        for i in range(rows):
            for j in range(cols):
                m = i
                n = j
                m2 = 2 * i
                m21 = 2 * i + 1
                n2 = 2 * j
                n21 = 2 * j + 1
                if m21 < in_m.shape[0] and n21 < in_m.shape[1]:  # 如果右下都在图像里面
                    if (in_m[m2, n2] == HOLE or in_m[m2, n21] == HOLE
                            or in_m[m21, n2] == HOLE or in_m[m21, n21] == HOLE):
                        out_m[i, j] = HOLE
                    elif (in_m[m2, n2] == BACK or in_m[m2, n21] == BACK
                          or in_m[m21, n2] == BACK or in_m[m21, n21] == BACK):
                        out_m[m, n] = BACK
                    else:
                        out_m[m, n] = SEARCH
                elif m21 < in_m.shape[0] and n21 == in_m.shape[1]:  # 边缘情况
                    if in_m[m2, n2] == HOLE or in_m[m21, n2] == HOLE:
                        out_m[i, j] = HOLE
                    elif in_m[m2, n2] == BACK or in_m[m21, n2] == BACK:
                        out_m[m, n] = BACK
                    else:
                        out_m[m, n] = SEARCH
                elif m21 == in_m.shape[0] and n21 < in_m.shape[1]:
                    if in_m[m2, n2] == HOLE or in_m[m2, n21] == HOLE:
                        out_m[i, j] = HOLE
                    elif in_m[m2, n2] == BACK or in_m[m2, n21] == BACK:
                        out_m[m, n] = BACK
                    else:
                        out_m[m, n] = SEARCH
                else:
                    if in_m[m2, n2] == HOLE:
                        out_m[i, j] = HOLE
                    elif in_m[m2, n2] == BACK:
                        out_m[m, n] = BACK
                    else:
                        out_m[m, n] = SEARCH
        return out_m

    def pyr_up_off(self, in_o, in_m):
        # Pyramid up the offset
        rows = in_m.shape[0]
        cols = in_m.shape[1]
        out_o = np.zeros((rows, cols, 2))  # 假设out_o为2通道的浮动矩阵
        # 扩展过程
        for i in range(in_o.shape[0]):
            for j in range(in_o.shape[1]):
                m = i
                n = j
                m2 = 2 * i
                m21 = 2 * i + 1
                n2 = 2 * j
                n21 = 2 * j + 1

                if m21 < out_o.shape[0] and n21 < out_o.shape[1]:
                    out_o[m2, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n2, 1] = in_o[m, n, 1] * 2
                    out_o[m21, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m21, n2, 1] = in_o[m, n, 1] * 2
                    out_o[m2, n21, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n21, 1] = in_o[m, n, 1] * 2
                    out_o[m21, n21, 0] = in_o[m, n, 0] * 2
                    out_o[m21, n21, 1] = in_o[m, n, 1] * 2
                elif m21 < out_o.shape[0] and n21 == out_o.shape[1]:
                    out_o[m2, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n2, 1] = in_o[m, n, 1] * 2
                    out_o[m21, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m21, n2, 1] = in_o[m, n, 1] * 2
                elif m21 == out_o.shape[0] and n21 < out_o.shape[1]:
                    out_o[m2, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n2, 1] = in_o[m, n, 1] * 2
                    out_o[m2, n21, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n21, 1] = in_o[m, n, 1] * 2
                else:
                    out_o[m2, n2, 0] = in_o[m, n, 0] * 2
                    out_o[m2, n2, 1] = in_o[m, n, 1] * 2
        return out_o

    def run(self):
        Srcs = [None] * 30
        Dsts = [None] * 30
        Masks = [None] * 30
        Masks2 = [None] * 30
        Offs = [None] * 30
        Srcs[0] = self.src_latent  # 原始图像
        Dsts[0] = self.dst_latent  # 输出结果图像
        Masks[0] = self.mask_img  # 掩模图像
        Offs[0] = self.offset_img  # 偏置图像
        # 进一步把search部分分为：边缘的不可进入black区域 和 可进入search部分
        Masks2[0] = self.init_mask(Masks[0])
        i = 0  # 金字塔层级计数
        print(f"PyrDown Step {i}")
        # 降采样4种类型窗口
        while (i < self.pyr_iteration
               and Dsts[i].shape[2] > self.min_window
               and Dsts[i].shape[3] > self.min_window):
            print(f"PyrDown Step {i + 1}")
            # 使用OpenCV的pyrDown函数进行降采样
            Srcs[i + 1] = self.pyr_down_latent(Srcs[i])
            Dsts[i + 1] = self.pyr_down_latent(Dsts[i])
            # 自定义降采样掩码
            Masks[i + 1] = self.pyr_down_mask(Masks[i])
            # 对下个层级的掩码矩阵分化为black和search
            Masks2[i + 1] = self.init_mask(Masks[i + 1])
            i += 1
        # 初始化偏置地图
        Offs[i] = self.init_off(Masks2[i])  # i为5时初始化此偏置图像，i为5时对应分辨率最低的掩模图像Masks2
        # 在完成初始化后的图像中执行

        # patchmatch循环算法 ———— 传播，随机搜索
        while i >= 0:
            print(f"PyrUp Step {i}")
            # 记录当前图片最大的宽度
            self.max_window = max(Srcs[i].shape[2], Srcs[i].shape[3])
            # 最开始，用初始偏置地图在像素级别上修复像素
            Dsts[i] = self.generate_image2(Dsts[i], Srcs[i], Masks2[i], Offs[i])

            # 修复当前金字塔层级图像
            for j in range(self.ann_iteration + i * 5):
                odd = j
                print(f"ANN {j} start")
                # 修复图像入口函数GenerateImage
                # import pdb; pdb.set_trace()
                Dsts[i] = self.generate_image(Dsts[i], Srcs[i], Masks2[i], Offs[i], odd)
                print(f"ANN {j} end")
            # 将偏置图升采样
            if i > 0:
                Offs[i - 1] = self.pyr_up_off(Offs[i], Masks2[i - 1])
            i -= 1
        return Dsts[0]
        #return self.dst_latent
