import torch.nn as nn
import torch
from torch.distributions.uniform import Uniform
import numpy as np 


class BaseDense(nn.Module):
    
    def __init__(self, 
                input_dim, 
                output_dim, 
                hidden_dims = None,
                activation_func = nn.LeakyReLU,
                dropout = 0.0,
                input_dropout = 0.0,
                batch_norm = False
                ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = []
        layers = []

        if input_dropout > 0:
            layers.append(nn.Dropout(p = input_dropout))

        dims = [input_dim] + hidden_dims
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation_func())
            if dropout > 0:
               layers.append(nn.Dropout(p = dropout))
        last_dim = hidden_dims[-1] if hidden_dims else input_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x_hat = self.model(x)
        return x_hat
    
    def set_dropout_p(self, p):
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = p


class VEncoder(BaseDense):

    def __init__(self, input_dim, latent_dim, 
              hidden_dims, activation_func = nn.LeakyReLU):
        super().__init__(input_dim = input_dim, 
                        output_dim = 2*latent_dim, 
                        hidden_dims = hidden_dims,
                        activation_func=activation_func)

class VDecoder(BaseDense):

    def __init__(self, latent_dim, output_dim, 
                 hidden_dims, activation_func = nn.LeakyReLU):
                super().__init__(input_dim = latent_dim, 
                        output_dim = output_dim, 
                        hidden_dims = hidden_dims,
                        activation_func=activation_func)
                

class VAE(nn.Module):

    def __init__(self, input_dim, latent_dim, 
                 hidden_dims, activation_func = nn.LeakyReLU):
      super().__init__()
      self.encoder = VEncoder(input_dim, latent_dim, hidden_dims,
                              activation_func = activation_func)
      self.decoder  = VDecoder(latent_dim, input_dim, hidden_dims,
                              activation_func = activation_func) 
      self.latent_dim = latent_dim

    def reparametrization_trick(self, mu, log_var):
       log_var = torch.clamp(log_var, min=-10, max=10)
       std = torch.exp(0.5*log_var)
       epsilon = torch.randn_like(std)
       return mu + epsilon*std

    def forward(self, x):
       y = self.encoder(x)
       
       mu, log_var = torch.chunk(y, chunks =2, dim = -1)
       z = self.reparametrization_trick(mu, log_var)
       x_hat = self.decoder(z)
       return x_hat, mu, log_var
    

class AE(nn.Module):

    def __init__(self,
                 input_dim, 
                 latent_dim, 
                 hidden_dims, 
                 dropout : float = 0.0,
                 input_dropout : float = 0.0,
                 batch_norm = True,
                 activation_func = nn.LeakyReLU):
        
        super().__init__()
        
        self.encoder = BaseDense(input_dim, 
                                 latent_dim,
                                 hidden_dims=hidden_dims,
                                 activation_func=activation_func,
                                 dropout=dropout,
                                 batch_norm=batch_norm,
                                 input_dropout=input_dropout)
        self.decoder = BaseDense(latent_dim,
                                 input_dim, 
                                 hidden_dims=hidden_dims[::-1],
                                 dropout=dropout,
                                 batch_norm=batch_norm,
                                 )
    def forward(self, x):
        z = self.encoder(x)
        xhat = self.decoder(z)
        return xhat
    
    def set_dropout_p(self, p):
        self.encoder.set_dropout_p(p)
        self.decoder.set_dropout_p(p)
    
    @torch.inference_mode()
    def get_embeddings(self, x):
        was_training = self.training
        self.eval()
        encoded = self.encoder(x)
        if was_training:
            self.train()
        return encoded

\


    
class SCARF(nn.Module):
    """
    Adapted from https://github.com/clabrugere/pytorch-scarf with 
    addition of fine-tuning head
    """
    
    def __init__(self, 
                 input_dim : int, 
                 encoder_output_dim : int,
                 pre_train_head_output_dim : int,
                 class_head_output_dim : int,
                 encoder_hidden_dims : list,
                 pre_train_head_hidden_dims : list,
                 class_head_hidden_dims : list,
                 reference_data = None,
                 corruption_rate : float = 0.6,
                 dropout : float = 0.0,
                 input_dropout : float = 0.0,
                 batch_norm = True,
                 activation_func = nn.SiLU
                ):
        
        super().__init__()
        self.encoder = BaseDense(input_dim, 
                                 encoder_output_dim,
                                 encoder_hidden_dims,
                                 activation_func=activation_func,
                                 dropout=dropout,
                                 batch_norm=batch_norm,
                                 input_dropout=input_dropout,
                                 )
        
        self.pretraining_head = BaseDense(encoder_output_dim, 
                                         pre_train_head_output_dim,
                                         pre_train_head_hidden_dims, 
                                         activation_func=activation_func,
                                         dropout=dropout,
                                         batch_norm=batch_norm
                                         )

        self.classification_head = BaseDense(encoder_output_dim,
                                             class_head_output_dim,
                                             class_head_hidden_dims,
                                             activation_func=activation_func,
                                             dropout=dropout,
                                             batch_norm=batch_norm
                                             )
        
        self.register_buffer("reference_data", 
                             torch.as_tensor(reference_data, dtype = torch.float32) if reference_data is not None else None
                             persistent = False)
                                
        self.corruption_rate = corruption_rate
    

    def corrupt(self, x):
        n, d = x.shape
        reference = self.reference_data

        if reference is None:
            reference = x

        corruption_mask = torch.rand_like(x) < self.corruption_rate
        random_rows = torch.randint(0, reference.shape[0], (n, d), device=x.device)
        columns = torch.arange(d, device=x.device)
        x_random = reference[random_rows, columns]
        x_corrupted = torch.where(corruption_mask, x_random, x)

        return x_corrupted

    def pretraining_forward(self, x):
        x_corrupted = self.corrupt(x)
        encoded = self.encoder(x)
        encoded_corrupted = self.encoder(x_corrupted)
        embeddings = self.pretraining_head(encoded)
        embeddings_corrupted = self.pretraining_head(encoded_corrupted)
        embeddings = nn.functional.normalize(embeddings, dim = 1)
        embeddings_corrupted = nn.functional.normalize(embeddings_corrupted, dim = 1) 
        return embeddings, embeddings_corrupted
    
    def classification_forward(self, x):
        encoded = self.encoder(x)
        x_hat = self.classification_head(encoded)
        return x_hat

    def forward(self, x):
        return self.classification_forward(x)
    
    def freeze_encoder(self, unfreeze_last_n = 0):
        """Freeze all the encoder layers but the last   unfreeze_last_n"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        if unfreeze_last_n > 0:
            layers = list(self.encoder.model.children())
            layers = [layer for layer in layers if isinstance(layer, nn.Linear)]
            for layer in layers[-unfreeze_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True
        return self
    
    def unfreeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = True
        return self
    
    def set_dropout_p(self, p):
        self.encoder.set_dropout_p(p)
        self.pretraining_head.set_dropout_p(p)
        self.classification_head.set_dropout_p(p)
        
    @torch.inference_mode()
    def get_embeddings(self, x):
        was_training = self.training
        self.eval()
        encoded = self.encoder(x)
        if was_training:
           self.train()
        return encoded

class DropConnect(nn.Linear):

    def __init__(self, in_features, out_features, 
                 p = 0.0, bias = True):
        super().__init__(in_features = in_features, out_features = out_features, bias = bias)
        self.p = p
        self.force_dropconnect = False

    def forward(self, x):
        
        use_dropconnect = (self.force_dropconnect or self.training) and self.p >0

        if use_dropconnect:
            weight = nn.functional.dropout(self.weight, p = self.p, training=True)
        else:
            weight = self.weight
        
        xhat = nn.functional.linear(x, weight = weight, bias = self.bias)
        return xhat

class DropConnectDense(nn.Module):
    
    def __init__(self, 
                input_dim, 
                output_dim, 
                hidden_dims = None,
                activation_func = nn.LeakyReLU,
                dropconnect = 0.0,
                batch_norm = False,
                bias = True,
                ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = []
        layers = []

        dims = [input_dim] + hidden_dims
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(DropConnect(in_dim, out_dim, p = dropconnect, bias = bias))
            if batch_norm:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation_func())
        last_dim = hidden_dims[-1] if hidden_dims else input_dim
        layers.append(DropConnect(last_dim, output_dim, p = dropconnect, bias = bias))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x_hat = self.model(x)
        return x_hat


class STAB(nn.Module):
    
    def __init__(self, 
                 input_dim : int, 
                 encoder_output_dim : int,
                 encoder_hidden_dims : list,
                 predictor_hidden_dims : list,
                 dropconnect : float = 0.1,
                 batch_norm = True,
                 activation_func = nn.LeakyReLU,
                 bias = True,
                ):
        
        super().__init__()

        self.encoder = DropConnectDense(input_dim =  input_dim,
                                        output_dim = encoder_output_dim,
                                        hidden_dims = encoder_hidden_dims,
                                        activation_func = activation_func,
                                        dropconnect = dropconnect,
                                        batch_norm = batch_norm,
                                        bias = bias)
        
        self.predictor = BaseDense(input_dim=encoder_output_dim,
                                   output_dim=encoder_output_dim,
                                   hidden_dims=predictor_hidden_dims,
                                   activation_func=activation_func,
                                   batch_norm=batch_norm)
        
    def forward(self, x):
        z1 = self.encoder(x)
        z2 = self.encoder(x)
        y1 = self.predictor(z1)
        y2 = self.predictor(z2)
        return z1, z2, y1, y2
    
    
    @torch.inference_mode()
    def get_embeddings(self, x, normalize = False):
        was_training = self.training
        self.eval()
        encoded = self.encoder(x)
        if normalize:
            encoded = nn.functional.normalize(encoded, dim=1)
        if was_training:
           self.train()
        return encoded
    
    def set_force_dropconnect(self, value=True):
        """Allows to use DropConnect also in eval() mode for validation loss"""
        for module in self.modules():
            if isinstance(module, DropConnect):
                module.force_dropconnect = value


class IOB(AE):

    def __init__(self, 
                 input_dim, 
                 latent_dim, 
                 hidden_dims, 
                 dropout : float = 0.0,
                 input_dropout : float = 0.0,
                 batch_norm = True,
                 activation_func = nn.LeakyReLU):
        super().__init__(input_dim=input_dim,
                         latent_dim = latent_dim,
                         hidden_dims=hidden_dims,
                         dropout = dropout,
                         input_dropout=input_dropout,
                         batch_norm=batch_norm,
                         activation_func=activation_func)
        
        self.latent_dim = latent_dim

    def mask_latent(self, z, n_open : int):
        if (n_open < 0) or (n_open > self.latent_dim):
            raise ValueError(f"n_open must be between 0 and {self.latent_dim}")
        z_masked = torch.zeros_like(z)
        z_masked[:, :n_open] = z[:,:n_open]
        return z_masked

    def forward(self, x, n_open = None):
        if n_open is None:
            n_open = self.latent_dim
        z = self.encoder(x)
        z_masked = self.mask_latent(z, n_open = n_open)
        xhat = self.decoder(z_masked)
        return xhat
    
    def forward_all(self, x):
        z = self.encoder(x)
        reconstructions= []
        for i in range(self.latent_dim+1):
            z_i = self.mask_latent(z, n_open = i)
            x_hat_i = self.decoder(z_i)
            reconstructions.append(x_hat_i)
        
        x_hat_all = torch.stack(reconstructions, dim = 0)

        return x_hat_all


class conditionedflowMLP(nn.Module):
    def __init__(self, Ndim, Ndim_condition, Nhidden = 2, ):
        super().__init__()
        input_layer = [nn.Linear(Ndim + 1 + Ndim_condition, 64),
                       nn.SiLU()]
        hidden_layers = []
        for i in range(Nhidden):
            hidden_layers.extend([nn.Linear(64, 64),nn.SiLU()])
        hidden_layers.append( nn.Linear(64, Ndim))
        self.net= nn.Sequential(*input_layer, *hidden_layers)
    def forward(self, x, t, condition):
        input_data = torch.cat([x,t, condition], dim =1)
        return self.net(input_data)
    
    @torch.inference_mode()
    def euler_integrate(self, x, condition, nsteps=100, return_trajectory=False):
        device = next(self.parameters()).device
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        condition = torch.as_tensor(condition, dtype=torch.float32, device=device)
    
        self.eval()
        xi = x.clone()
        dt = 1 / nsteps
    
        if return_trajectory:
            pos = []
    
        for i in range(nsteps):
            t = torch.full((len(x), 1), i/nsteps, device=device)
            v = self(xi, t, condition)
            xi = xi + v * dt
    
            if return_trajectory:
                pos.append(xi)

        result = torch.stack(pos, dim=0) if return_trajectory else xi
        return result.detach().cpu().numpy()
        
            
