import torch
import torch.nn as nn
import torch.nn.functional as F

import random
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

class GLU(nn.Module):
    def __init__(self, dim_in, dim_out, activation):
        super().__init__()
        self.act = activation
        self.proj = nn.Conv2d(dim_in, dim_out, 3, stride=1, padding=1)
        self.gate = nn.Conv2d(dim_in, dim_out, 3, stride=1, padding=1)

    def forward(self, x):
        x, gate = self.proj(x), self.gate(x)
        return x * self.act(gate)    
    
class UNetwork(nn.Module):
    def __init__(self, n_feature: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(n_feature, n_feature, (2, 4), 2, 1),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feature, n_feature, (2, 4), 2, 1)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(n_feature, n_feature, (1, 4), 2, 1),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(n_feature, n_feature, (2, 3), 2, 0)
        )
        
        self.hidden_size = n_feature*2*2
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size, n_feature),
            nn.Dropout(p=dropout, inplace=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(n_feature, self.hidden_size)
        )

    def forward(self, h):
        h1 = self.encoder(h)
        h2 = self.fc(h1.view(-1, self.hidden_size))
        h2 = h2.view(h1.size())
        h3 = self.decoder(h2)
        return h3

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
        
        # self.conv1 = nn.Conv2d(input_channels, 128, 3, 1, 1)
        # self.conv2 = nn.Conv2d(128, 64, 3, 1, 1)
        # self.conv3 = nn.Conv2d(64, 32, 3, 1, 1)
        # self.conv4 = nn.Conv2d(32, 16, 3, 1, 1)
        # self.conv5 = nn.Conv2d(16, 8, 3, 1, 1)
        # self.conv6 = nn.Conv2d(8, 3, 3, 1, 1)
        
        # self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            
        self.conv1 = nn.ConvTranspose2d(input_channels, 128, (4, 4), 2, 1)
        self.conv2 = nn.ConvTranspose2d(128, 64, (4, 4), 2, 1)
        self.conv3 = nn.ConvTranspose2d(64, 32, (4, 4), 2, 1)
        self.conv4 = nn.ConvTranspose2d(32, 16, (4, 4), 2, 1)
        self.conv5 = nn.ConvTranspose2d(16, 3, (4, 4), 2, 1)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.activation = nn.LeakyReLU(0.2)
        
    def forward(self, x):

        # x = self.activation(self.dropout(self.conv1(x)))
        # x = self.upsample(x)
        # x = self.activation(self.dropout(self.conv2(x)))
        # x = self.upsample(x)
        # x = self.activation(self.dropout(self.conv3(x)))
        # x = self.upsample(x)
        # x = self.activation(self.dropout(self.conv4(x)))
        # x = self.upsample(x)
        # x = self.activation(self.dropout(self.conv5(x)))
        # x = self.upsample(x)
        # x = self.conv6(x)
        
        x = self.activation(self.dropout(self.conv1(x)))
        x = self.activation(self.dropout(self.conv2(x)))
        x = self.activation(self.dropout(self.conv3(x)))
        x = self.activation(self.dropout(self.conv4(x)))
        x = self.conv5(x)
        
        return x # => torch.Size([2, 3, 64, 288])
    
class ForwardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n_inputs = 3
        self.n_pred = 20-self.n_inputs
        self.n_latent = 64
        
        self.hidden_channel = 16 
        self.hidden_dim = self.hidden_channel * 3 * 9
        self.state_encoder = MLP(self.n_inputs*5, self.hidden_channel, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1)
        self.action_encoder = MLP(5, self.hidden_channel, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1) # one hot encode action
        self.latent_encoder = MLP(self.n_latent, self.hidden_channel, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1)
        self.img_encoder = Encoder(self.n_inputs, self.hidden_channel, dropout=0.1)
        
        self.aggr_latent = MLP(self.hidden_dim*4, self.hidden_dim, self.hidden_dim, num_layers=3, slope=0.2, dropout=0.1)
        self.glu = GLU(3, 3, activation=nn.ReLU())
        # self.u_network = UNetwork(self.hidden_channel, dropout=0.1)
        
        self.target_img_encoder = Encoder(1, self.hidden_channel, dropout=0.1)
        self.img_decoder = Decoder(self.hidden_channel, dropout=0.1)
        self.state_decoder = MLP(self.hidden_dim, self.hidden_channel, 5, num_layers=3, slope=0.2, dropout=0.1)
        self.done_decoder = MLP(self.hidden_dim, self.hidden_channel, 1, num_layers=3, slope=0.2, dropout=0.1)
        self.latent_decoder = MLP(self.hidden_dim, self.hidden_channel, self.n_latent*2, num_layers=3, slope=0.2, dropout=0.1)
        self.reward_decoder = MLP(self.hidden_dim, self.hidden_channel, 1, num_layers=3, slope=0.2, dropout=0.1)
        
    def one_hot(self, x):
        return F.one_hot(x, num_classes=5).float()
    
    def reparameterize(self, mu, logvar, sample):
        if self.training or sample:
            std = logvar.mul(0.5).exp_()
            eps = std.data.new(std.size()).normal_()
            return eps.mul(std).add_(mu)
        else:
            return mu
    
    def forward_step(self, states, images, action, z = None, target_image = None, latent_dropout=0.0):
        B = states.shape[0]
        state = self.state_encoder(states.contiguous().view(B, -1))
        action = self.action_encoder(self.one_hot(action))
        image = self.img_encoder(images)
        kld_loss = None
        
        if z is None:
            assert target_image is not None, "target image is required for training"
            target_image = self.target_img_encoder(target_image)
            z, kld_loss = self.get_latent(state, image, target_image, latent_dropout=latent_dropout)
            
        latent = self.latent_encoder(z)
        
        hx = torch.cat([state.flatten(1), image.flatten(1), action.flatten(1), latent.flatten(1)], dim=-1)
        hx = self.aggr_latent(hx).view(image.shape)
        # alpha = 0.1
        # hx = (1-alpha) * self.u_network(hx) + alpha * hx
        
        pred_image = self.img_decoder(hx)
        pred_state = self.state_decoder(hx.view(B, -1))
        pred_done = self.done_decoder(hx.view(B, -1))
        pred_reward = self.reward_decoder(hx.view(B, -1))
        pred_reward = torch.sigmoid(pred_reward)
        
        pred_image = torch.clamp(self.glu(pred_image + images[:, -1]), 0.0, 1.0)
        pred_state = torch.clamp(pred_state + states[:, -1], min=-6, max=6)
        
        if kld_loss is not None:
            return (pred_image, pred_state, pred_done, pred_reward), kld_loss
        
        return pred_image, pred_state, pred_done, pred_reward
    
    def inference(self, sample, action=None, n_steps=10):
        images, states, actions = sample["images"][:, :self.n_inputs], sample["states"][:, :self.n_inputs], sample["actions"]
        pred_images, pred_states, pred_dones, pred_rewards = [], [], [], []
        batch_size = images.shape[0]
        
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
                
            z = torch.empty(batch_size, self.n_latent, device=images.device).normal_(0.0, 0.1)
            pred_image, pred_state, pred_done, pred_reward = self.forward_step(states, images, actions_, z=z)
            states = torch.cat([states[:, 1:self.n_inputs], pred_state.unsqueeze(1)], dim=1)
            images = torch.cat([images[:, 1:self.n_inputs], pred_image.unsqueeze(1)], dim=1)
            pred_images.append(pred_image)
            pred_states.append(pred_state)
            pred_dones.append(pred_done)
            pred_rewards.append(pred_reward)
            
        return torch.stack(pred_images, dim=1), torch.stack(pred_states, dim=1), torch.stack(pred_dones, dim=1), torch.stack(pred_rewards, dim=1)
    
    def forward(self, sample, n_steps, start_idx, latent_dropout=0.0, autoregressive=False):
        pred_images, pred_states, pred_dones, pred_rewards = [], [], [], []
        start = int(start_idx)
        total_kld_loss = torch.zeros(1, device=sample["states"].device)
        states = sample["states"][:, start:start + self.n_inputs]
        images = sample["images"][:, start:start + self.n_inputs]

        for i in range(0, n_steps):
            index = i + start
            t = index + self.n_inputs
            if not autoregressive:
                states = sample["states"][:, index:t]
                images = sample["images"][:, index:t]

            target_image = sample["images"][:, [t]]
            actions = sample["actions"][:, [t]]

            (pred_image, pred_state, pred_done, pred_reward), kld_loss = self.forward_step(
                states, images, actions, target_image=target_image, latent_dropout=latent_dropout,
            )
            total_kld_loss = total_kld_loss + kld_loss
            if autoregressive:
                states = torch.cat([states[:, 1:self.n_inputs], pred_state.unsqueeze(1)], dim=1)
                images = torch.cat([images[:, 1:self.n_inputs], pred_image.unsqueeze(1)], dim=1)
            pred_images.append(pred_image)
            pred_states.append(pred_state)
            pred_dones.append(pred_done)
            pred_rewards.append(pred_reward)
            
        return (
            torch.stack(pred_images, dim=1), 
            torch.stack(pred_states, dim=1), 
            torch.stack(pred_dones, dim=1), 
            torch.stack(pred_rewards, dim=1),
        ), total_kld_loss / max(n_steps, 1)

    def get_latent(self, state, image, target_image, latent_dropout=0.0):
        kld_loss = torch.zeros(1, device=state.device)
        batch_size = state.shape[0]
        
        if random.random() < latent_dropout:
            z = torch.randn(batch_size, self.n_latent, device=state.device)
        else:
            h_x = image + state.view(image.size())             
            hz = h_x + target_image
    
            mu_logvar = self.latent_decoder(hz.view(batch_size, -1)).view(batch_size, 2, -1)
            mu = mu_logvar[:, 0]
            logvar = torch.clamp(mu_logvar[:, 1], min=-10, max=4)
            
            z = self.reparameterize(mu, logvar, True)
            
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kld /= batch_size
            kld_loss = kld_loss + kld
            
        return z, kld_loss