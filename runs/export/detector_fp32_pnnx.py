import os
import numpy as np
import tempfile, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision
    import torchaudio
except:
    pass

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.convbn2d_0 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=3, kernel_size=(3,3), out_channels=16, padding=(1,1), padding_mode='zeros', stride=(2,2))
        self.backbone_stem_act = nn.ReLU()
        self.convbn2d_1 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=16, kernel_size=(3,3), out_channels=16, padding=(1,1), padding_mode='zeros', stride=(2,2))
        self.backbone_stages_0_0_act = nn.ReLU()
        self.convbn2d_2 = nn.Conv2d(bias=True, dilation=(1,1), groups=16, in_channels=16, kernel_size=(3,3), out_channels=16, padding=(1,1), padding_mode='zeros', stride=(2,2))
        self.backbone_stages_1_0_dw_act = nn.ReLU()
        self.convbn2d_3 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=16, kernel_size=(1,1), out_channels=32, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_1_0_pw_act = nn.ReLU()
        self.convbn2d_4 = nn.Conv2d(bias=True, dilation=(1,1), groups=32, in_channels=32, kernel_size=(3,3), out_channels=32, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_1_1_dw_act = nn.ReLU()
        self.convbn2d_5 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=32, kernel_size=(1,1), out_channels=32, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_1_1_pw_act = nn.ReLU()
        self.convbn2d_6 = nn.Conv2d(bias=True, dilation=(1,1), groups=32, in_channels=32, kernel_size=(3,3), out_channels=32, padding=(1,1), padding_mode='zeros', stride=(2,2))
        self.backbone_stages_2_0_dw_act = nn.ReLU()
        self.convbn2d_7 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=32, kernel_size=(1,1), out_channels=48, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_2_0_pw_act = nn.ReLU()
        self.convbn2d_8 = nn.Conv2d(bias=True, dilation=(1,1), groups=48, in_channels=48, kernel_size=(3,3), out_channels=48, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_2_1_dw_act = nn.ReLU()
        self.convbn2d_9 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=48, kernel_size=(1,1), out_channels=48, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_2_1_pw_act = nn.ReLU()
        self.convbn2d_10 = nn.Conv2d(bias=True, dilation=(1,1), groups=48, in_channels=48, kernel_size=(3,3), out_channels=48, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_2_2_dw_act = nn.ReLU()
        self.convbn2d_11 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=48, kernel_size=(1,1), out_channels=48, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_2_2_pw_act = nn.ReLU()
        self.convbn2d_12 = nn.Conv2d(bias=True, dilation=(1,1), groups=48, in_channels=48, kernel_size=(3,3), out_channels=48, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_0_dw_act = nn.ReLU()
        self.convbn2d_13 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=48, kernel_size=(1,1), out_channels=96, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_0_pw_act = nn.ReLU()
        self.convbn2d_14 = nn.Conv2d(bias=True, dilation=(1,1), groups=96, in_channels=96, kernel_size=(3,3), out_channels=96, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_1_dw_act = nn.ReLU()
        self.convbn2d_15 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=96, kernel_size=(1,1), out_channels=96, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_1_pw_act = nn.ReLU()
        self.convbn2d_16 = nn.Conv2d(bias=True, dilation=(1,1), groups=96, in_channels=96, kernel_size=(3,3), out_channels=96, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_2_dw_act = nn.ReLU()
        self.convbn2d_17 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=96, kernel_size=(1,1), out_channels=96, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.backbone_stages_3_2_pw_act = nn.ReLU()
        self.convbn2d_18 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=96, kernel_size=(3,3), out_channels=64, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.head_shared_act = nn.ReLU()
        self.head_cls_conv = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(1,1), out_channels=4, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.convbn2d_19 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(3,3), out_channels=32, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.head_reg_trunk_act = nn.ReLU()
        self.head_reg_conv = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=32, kernel_size=(1,1), out_channels=4, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.head_obj_conv = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(1,1), out_channels=1, padding=(0,0), padding_mode='zeros', stride=(1,1))

        archive = zipfile.ZipFile('runs/export/detector_fp32.pnnx.bin', 'r')
        self.convbn2d_0.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_0.bias', (16), 'float32')
        self.convbn2d_0.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_0.weight', (16,3,3,3), 'float32')
        self.convbn2d_1.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_1.bias', (16), 'float32')
        self.convbn2d_1.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_1.weight', (16,16,3,3), 'float32')
        self.convbn2d_2.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_2.bias', (16), 'float32')
        self.convbn2d_2.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_2.weight', (16,1,3,3), 'float32')
        self.convbn2d_3.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_3.bias', (32), 'float32')
        self.convbn2d_3.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_3.weight', (32,16,1,1), 'float32')
        self.convbn2d_4.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_4.bias', (32), 'float32')
        self.convbn2d_4.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_4.weight', (32,1,3,3), 'float32')
        self.convbn2d_5.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_5.bias', (32), 'float32')
        self.convbn2d_5.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_5.weight', (32,32,1,1), 'float32')
        self.convbn2d_6.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_6.bias', (32), 'float32')
        self.convbn2d_6.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_6.weight', (32,1,3,3), 'float32')
        self.convbn2d_7.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_7.bias', (48), 'float32')
        self.convbn2d_7.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_7.weight', (48,32,1,1), 'float32')
        self.convbn2d_8.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_8.bias', (48), 'float32')
        self.convbn2d_8.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_8.weight', (48,1,3,3), 'float32')
        self.convbn2d_9.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_9.bias', (48), 'float32')
        self.convbn2d_9.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_9.weight', (48,48,1,1), 'float32')
        self.convbn2d_10.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_10.bias', (48), 'float32')
        self.convbn2d_10.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_10.weight', (48,1,3,3), 'float32')
        self.convbn2d_11.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_11.bias', (48), 'float32')
        self.convbn2d_11.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_11.weight', (48,48,1,1), 'float32')
        self.convbn2d_12.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_12.bias', (48), 'float32')
        self.convbn2d_12.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_12.weight', (48,1,3,3), 'float32')
        self.convbn2d_13.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_13.bias', (96), 'float32')
        self.convbn2d_13.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_13.weight', (96,48,1,1), 'float32')
        self.convbn2d_14.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_14.bias', (96), 'float32')
        self.convbn2d_14.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_14.weight', (96,1,3,3), 'float32')
        self.convbn2d_15.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_15.bias', (96), 'float32')
        self.convbn2d_15.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_15.weight', (96,96,1,1), 'float32')
        self.convbn2d_16.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_16.bias', (96), 'float32')
        self.convbn2d_16.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_16.weight', (96,1,3,3), 'float32')
        self.convbn2d_17.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_17.bias', (96), 'float32')
        self.convbn2d_17.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_17.weight', (96,96,1,1), 'float32')
        self.convbn2d_18.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_18.bias', (64), 'float32')
        self.convbn2d_18.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_18.weight', (64,96,3,3), 'float32')
        self.head_cls_conv.bias = self.load_pnnx_bin_as_parameter(archive, 'head.cls_conv.bias', (4), 'float32')
        self.head_cls_conv.weight = self.load_pnnx_bin_as_parameter(archive, 'head.cls_conv.weight', (4,64,1,1), 'float32')
        self.convbn2d_19.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_19.bias', (32), 'float32')
        self.convbn2d_19.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_19.weight', (32,64,3,3), 'float32')
        self.head_reg_conv.bias = self.load_pnnx_bin_as_parameter(archive, 'head.reg_conv.bias', (4), 'float32')
        self.head_reg_conv.weight = self.load_pnnx_bin_as_parameter(archive, 'head.reg_conv.weight', (4,32,1,1), 'float32')
        self.head_obj_conv.bias = self.load_pnnx_bin_as_parameter(archive, 'head.obj_conv.bias', (1), 'float32')
        self.head_obj_conv.weight = self.load_pnnx_bin_as_parameter(archive, 'head.obj_conv.weight', (1,64,1,1), 'float32')
        archive.close()

    def load_pnnx_bin_as_parameter(self, archive, key, shape, dtype, requires_grad=True):
        return nn.Parameter(self.load_pnnx_bin_as_tensor(archive, key, shape, dtype), requires_grad)

    def load_pnnx_bin_as_tensor(self, archive, key, shape, dtype):
        fd, tmppath = tempfile.mkstemp()
        with os.fdopen(fd, 'wb') as tmpf, archive.open(key) as keyfile:
            tmpf.write(keyfile.read())
        m = np.memmap(tmppath, dtype=dtype, mode='r', shape=shape).copy()
        os.remove(tmppath)
        return torch.from_numpy(m)

    def forward(self, v_0):
        v_1 = self.convbn2d_0(v_0)
        v_2 = self.backbone_stem_act(v_1)
        v_3 = self.convbn2d_1(v_2)
        v_4 = self.backbone_stages_0_0_act(v_3)
        v_5 = self.convbn2d_2(v_4)
        v_6 = self.backbone_stages_1_0_dw_act(v_5)
        v_7 = self.convbn2d_3(v_6)
        v_8 = self.backbone_stages_1_0_pw_act(v_7)
        v_9 = self.convbn2d_4(v_8)
        v_10 = self.backbone_stages_1_1_dw_act(v_9)
        v_11 = self.convbn2d_5(v_10)
        v_12 = self.backbone_stages_1_1_pw_act(v_11)
        v_13 = self.convbn2d_6(v_12)
        v_14 = self.backbone_stages_2_0_dw_act(v_13)
        v_15 = self.convbn2d_7(v_14)
        v_16 = self.backbone_stages_2_0_pw_act(v_15)
        v_17 = self.convbn2d_8(v_16)
        v_18 = self.backbone_stages_2_1_dw_act(v_17)
        v_19 = self.convbn2d_9(v_18)
        v_20 = self.backbone_stages_2_1_pw_act(v_19)
        v_21 = self.convbn2d_10(v_20)
        v_22 = self.backbone_stages_2_2_dw_act(v_21)
        v_23 = self.convbn2d_11(v_22)
        v_24 = self.backbone_stages_2_2_pw_act(v_23)
        v_25 = self.convbn2d_12(v_24)
        v_26 = self.backbone_stages_3_0_dw_act(v_25)
        v_27 = self.convbn2d_13(v_26)
        v_28 = self.backbone_stages_3_0_pw_act(v_27)
        v_29 = self.convbn2d_14(v_28)
        v_30 = self.backbone_stages_3_1_dw_act(v_29)
        v_31 = self.convbn2d_15(v_30)
        v_32 = self.backbone_stages_3_1_pw_act(v_31)
        v_33 = self.convbn2d_16(v_32)
        v_34 = self.backbone_stages_3_2_dw_act(v_33)
        v_35 = self.convbn2d_17(v_34)
        v_36 = self.backbone_stages_3_2_pw_act(v_35)
        v_37 = self.convbn2d_18(v_36)
        v_38 = self.head_shared_act(v_37)
        v_39 = self.head_cls_conv(v_38)
        v_40 = self.convbn2d_19(v_38)
        v_41 = self.head_reg_trunk_act(v_40)
        v_42 = self.head_reg_conv(v_41)
        v_43 = self.head_obj_conv(v_38)
        v_44 = F.relu(v_42)
        v_45 = (v_39, v_44, v_43, )
        return v_45

def export_torchscript():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 320, 320, dtype=torch.float)

    mod = torch.jit.trace(net, v_0)
    mod.save("runs/export/detector_fp32_pnnx.py.pt")

def export_onnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 320, 320, dtype=torch.float)

    torch.onnx.export(net, v_0, "runs/export/detector_fp32_pnnx.py.onnx", export_params=True, operator_export_type=torch.onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK, opset_version=13, input_names=['in0'], output_names=['out0'])

def export_pnnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 320, 320, dtype=torch.float)

    import pnnx
    pnnx.export(net, "runs/export/detector_fp32_pnnx.py.pt", v_0)

def export_ncnn():
    export_pnnx()

@torch.no_grad()
def test_inference():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 320, 320, dtype=torch.float)

    return net(v_0)

if __name__ == "__main__":
    print(test_inference())
