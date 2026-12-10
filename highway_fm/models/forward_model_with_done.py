import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, slope=0.2, dropout=0.0):
        super().__init__()
        self.num_layers = num_layers
        self.slope = slope
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.leaky_relu(self.dropout(layer(x)), self.slope) if i < self.num_layers - 1 else layer(x)
        return x

class ResidualUpsampling(nn.Module):
    def __init__(self, input_channel: int, output_channel: int, size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(input_channel, input_channel, kernel_size=(4, 4),
                                                 stride=(2, 2), padding=(1, 1))

        if isinstance(size, int):
            self.up_sampling = nn.Upsample(scale_factor=(float(size), float(size)))
        else:
            self.up_sampling = nn.Upsample(size=size)
        self.output_conv = nn.Conv2d(input_channel, output_channel, kernel_size=(3, 3),
                                     padding='same')
        self.activation_1 = nn.ReLU()   # PReLU
        self.activation_2 = nn.ReLU()

    def forward(self, input):
        # inputs [0]: feature map of lower resolution
        # inputs [1]: feature map with resolution of inputs[0] x 2
        x_residual = self.conv_transpose(input)
        x_residual = self.activation_1(x_residual)
        x_identity = self.up_sampling(input)

        x = x_residual + x_identity
        x = self.output_conv(x)
        x = self.activation_2(x)
        return x
    
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2),
            nn.BatchNorm2d(out_channels)
        )
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, input):
        shortcut = self.shortcut(input)
        input = nn.ReLU()(self.bn1(self.conv1(input)))
        input = nn.ReLU()(self.bn2(self.conv2(input)))
        input = input + shortcut
        return nn.ReLU()(input)
    
class Encoder(nn.Module):
    def __init__(self, n_inputs, out_channels, dropout=0.0) -> None:
        super().__init__()
        self.n_inputs = n_inputs
        self.n_channels = 3
        self.n_features = [out_channels // 2 ** i for i in range(4)]
        
        self.conv1 = nn.Conv2d(self.n_inputs*self.n_channels, 16, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.conv5 = nn.Conv2d(128, out_channels, 4, stride=2, padding=1)
        
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.activation = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.contiguous().view(B, T*C, H, W)
        x = self.activation(self.dropout(self.conv1(x)))
        x = self.activation(self.dropout(self.conv2(x)))
        x = self.activation(self.dropout(self.conv3(x)))
        x = self.activation(self.dropout(self.conv4(x)))
        x = self.conv5(x)
        return x # => torch.Size([2, 128, 10, 38])

class Decoder(nn.Module):
    def __init__(self, input_channels, dropout=0.0) -> None:
        super().__init__()
        
        # self.res1 = ResidualUpsampling(input_channels, 128, 2)
        # self.res2 = ResidualUpsampling(128, 64, 2)
        # self.res3 = ResidualUpsampling(64, 32, 2)
        # self.res4 = ResidualUpsampling(32, 16, 2)
        # self.res5 = ResidualUpsampling(16, 3, 2)
        
        self.conv1 = nn.ConvTranspose2d(input_channels, 128, (4, 4), 2, 1)
        self.conv2 = nn.ConvTranspose2d(128, 64, (4, 4), 2, 1)
        self.conv3 = nn.ConvTranspose2d(64, 32, (4, 4), 2, 1)
        self.conv4 = nn.ConvTranspose2d(32, 16, (4, 4), 2, 1)
        self.conv5 = nn.ConvTranspose2d(16, 3, (4, 4), 2, 1)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.activation = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        # x = self.activation(self.res1(x))
        # x = self.activation(self.res2(x))
        # x = self.activation(self.res3(x))
        # x = self.activation(self.res4(x))
        # x = self.res5(x)
        
        x = self.activation(self.dropout(self.conv1(x)))
        x = self.activation(self.dropout(self.conv2(x)))
        x = self.activation(self.dropout(self.conv3(x)))
        x = self.activation(self.dropout(self.conv4(x)))
        x = self.conv5(x)
        
        return x # => torch.Size([2, 3, 128, 576])
    
class ForwardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n_inputs = 3
        self.n_pred = 20-self.n_inputs
        
        self.hidden_channel = 256 
        self.hidden_dim = self.hidden_channel * 2 * 9
        self.state_encoder = MLP(self.n_inputs*5, self.hidden_channel, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1)
        self.action_encoder = MLP(5, self.hidden_channel, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1) # one hot encode action
        self.img_encoder = Encoder(self.n_inputs, self.hidden_channel, dropout=0.1)
        self.img_decoder = Decoder(self.hidden_channel, dropout=0.1)
        self.state_decoder = MLP(self.hidden_dim, self.hidden_channel, 5, num_layers=3, slope=0.2, dropout=0.1)
        self.done_decoder = MLP(self.hidden_dim, self.hidden_channel, 1, num_layers=3, slope=0.2, dropout=0.1)
        
    def one_hot(self, x):
        return F.one_hot(x, num_classes=5).float()
    
    def forward_step(self, states, images, action):
        B = states.shape[0]
        state = self.state_encoder(states.contiguous().view(B, -1))
        action = self.action_encoder(self.one_hot(action))
        image = self.img_encoder(images)
        hx = state.view(image.size()) + action.view(image.size()) + image
        
        pred_image = self.img_decoder(hx)
        pred_state = self.state_decoder(hx.view(B, -1))
        pred_done = self.done_decoder(hx.view(B, -1))
        
        pred_image = torch.sigmoid(pred_image + images[:, -1])
        pred_state = torch.clamp(pred_state + states[:, -1], min=-6, max=6)
        
        return pred_image, pred_state, pred_done
    
    def inference(self, sample, action=None, n_steps=10):
        images, states, actions = sample["images"][:, :self.n_inputs], sample["states"][:, :self.n_inputs], sample["actions"]
        pred_images, pred_states, pred_dones = [], [], []

        for i in range(n_steps):
            if isinstance(action, int):
                actions_ = torch.full_like(actions[:, [0]], action)
            elif isinstance(action, torch.Tensor):
                actions_ = action.to(actions.device).long()
                if actions_.ndim == 1:
                    actions_ = actions_.unsqueeze(1)
            elif action is None:
                step_idx = min(i + self.n_inputs, actions.shape[1] - 1)
                actions_ = actions[:, [step_idx]]
            else:
                actions_ = torch.full_like(actions[:, [0]], int(action))

            pred_image, pred_state, pred_done = self.forward_step(states, images, actions_)
            states = torch.cat([states[:, 1:self.n_inputs], pred_state.unsqueeze(1)], dim=1)
            images = torch.cat([images[:, 1:self.n_inputs], pred_image.unsqueeze(1)], dim=1)
            pred_images.append(pred_image)
            pred_states.append(pred_state)
            pred_dones.append(pred_done)

        return torch.stack(pred_images, dim=1), torch.stack(pred_states, dim=1), torch.stack(pred_dones, dim=1)

    def forward(self, sample):
        states, actions, images, dones = sample["states"], sample["actions"], sample["images"], sample["done"]
        pred_images, pred_states, pred_dones = [], [], []
        gt_images, gt_states, gt_dones = [], [], []

        n_steps = states.shape[1]
        for i in range(0, n_steps - self.n_inputs):
            pred_image, pred_state, pred_done = self.forward_step(
                states[:, i:i + self.n_inputs],
                images[:, i:i + self.n_inputs],
                actions[:, [i + self.n_inputs]],
            )
            pred_images.append(pred_image)
            pred_states.append(pred_state)
            pred_dones.append(pred_done)
            gt_images.append(images[:, i + self.n_inputs])
            gt_states.append(states[:, i + self.n_inputs])
            gt_dones.append(dones[:, i + self.n_inputs])

        return (
            torch.stack(pred_images, dim=1),
            torch.stack(pred_states, dim=1),
            torch.stack(pred_dones, dim=1),
            torch.stack(gt_images, dim=1),
            torch.stack(gt_states, dim=1),
            torch.stack(gt_dones, dim=1),
        )