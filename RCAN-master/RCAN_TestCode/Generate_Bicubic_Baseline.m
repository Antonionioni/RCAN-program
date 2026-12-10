function Generate_Bicubic_Baseline()
clear all; close all; clc

degradation = 'BI';
dataset = {'01_natural_landscape','02_architecture_urban','03_linear_edges_structures','04_texture_macro_details','05_people_human_scenes','06_objects_text_signs','07_lowlight_night_fog','08_water_sky_smooth'};
scale_all = [4];
ext = {'*.jpg', '*.png', '*.bmp'};
%#双三次插值法生成基线结果
for idx_set = 1:length(dataset)
%# 生成双三次插值法的结果
    for scale = scale_all
   % # 创建保存路径
        path_LR = fullfile('./LR/LRBI', dataset{idx_set}, ['x', num2str(scale)]);
        path_SR = fullfile('./SR', degradation, 'Bicubic', dataset{idx_set}, ['x', num2str(scale)]);
        if ~exist(path_SR, 'dir')
            mkdir(path_SR);
        end
%# 获取LR图像路径
        filepaths = [];
        for idx_ext = 1:length(ext)
            filepaths = cat(1, filepaths, dir(fullfile(path_LR, ext{idx_ext})));
        end
%# 对每张LR图像进行双三次插值，并保存结果
        for idx_im = 1:length(filepaths)
            name_LR = filepaths(idx_im).name;
%#imread函数读取LR图像
            im_LR = imread(fullfile(path_LR, name_LR));
%#imresize函数进行双三次插值,imresize函数的第三个参数指定插值方法为'bicubic'
            im_BI = imresize(im_LR, scale, 'bicubic');
%#生成SR图像的文件名，并保存结果
            name_SR = strrep(name_LR, 'LRBI', 'Bicubic');
%# imwrite函数保存SR图像
            imwrite(im_BI, fullfile(path_SR, name_SR));

            fprintf('Saved %s\n', name_SR);
        end
    end
end
end