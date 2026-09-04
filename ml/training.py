import torch
import torch.nn as nn
from ml import transform_fluxes
import numpy as np

from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score


def VAE_train_routine(dataloader, model, loss_fn, optimizer, beta = 1, 
                  device = "cpu",
                  verbose = True):
    
    model.train()
    tot_loss_epoch = 0.0
    mse_loss_epoch = 0.0
    kl_loss_epoch = 0.0
    
    num_batches = len(dataloader)
    for (data,) in dataloader:
        data = data.to(device)
        x_hat, mu, log_var = model(data)
        tot_loss, mse, kl = loss_fn(x_hat, data, mu, log_var, beta = beta)
        
        optimizer.zero_grad()
        tot_loss.backward()
        optimizer.step()
        
        tot_loss_epoch += tot_loss.item()
        mse_loss_epoch += mse.item()
        kl_loss_epoch += kl.item()

    tot_loss_epoch /= num_batches
    mse_loss_epoch /= num_batches
    kl_loss_epoch /= num_batches

    if verbose:
        print(f"Train: tot_loss = {tot_loss_epoch:>7f} -- MSE = {mse_loss_epoch:>7f} -- KL = {kl_loss_epoch:>7f}", flush = True)

    return tot_loss_epoch, mse_loss_epoch, kl_loss_epoch 



def VAE_validation_routine(dataloader, model, loss_fn, beta=1, 
                       device = "cpu",
                       verbose=True):
    model.eval()

    tot_loss_epoch = 0.0
    mse_loss_epoch = 0.0
    kl_loss_epoch = 0.0

    num_batches = len(dataloader)

    with torch.no_grad():
        for (data,) in dataloader:
            data = data.to(device)
            x_hat, mu, log_var = model(data)
            tot_loss, mse, kl = loss_fn(x_hat, data, mu, log_var, beta=beta)

            tot_loss_epoch += tot_loss.item()
            mse_loss_epoch += mse.item()
            kl_loss_epoch += kl.item()

    tot_loss_epoch /= num_batches
    mse_loss_epoch /= num_batches
    kl_loss_epoch /= num_batches

    if verbose:
        print(f"Validation: tot_loss = {tot_loss_epoch:>7f} -- MSE = {mse_loss_epoch:>7f} -- KL = {kl_loss_epoch:>7f}", flush = True)

    return tot_loss_epoch, mse_loss_epoch, kl_loss_epoch



def get_kl_loss(mu, log_var, beta = 1):
    kl = -0.5 * (1 + log_var - mu**2 - torch.exp(log_var))
    kl = torch.sum(kl, dim =-1) 
    kl = torch.mean(kl)
    return beta * kl

def VAE_loss_function(x_hat, x, mu, log_var, beta = 1):
    mse = nn.functional.mse_loss(x_hat, x, reduction ="mean")
    kl = get_kl_loss(mu, log_var, beta = beta)
    tot_loss = mse + kl
    return tot_loss, mse, kl 


def update_history_VAE(epoch, train_losses, val_losses, **kwargs):
    train_total, train_mse, train_kl = train_losses
    val_total, val_mse, val_kl = val_losses
    history ={}
    history["epoch"] = epoch
    history["train_total"] = train_total
    history["train_mse"] = train_mse
    history["train_kl"] = train_kl
    history["validation_total"] = val_total
    history["validation_mse"] = val_mse
    history["validation_kl"] =  val_kl
    history.update(**kwargs)
    return history


def get_beta(epoch, Nepochs, splits = [0.33, 0.55], floor_val =0.0, ceil_val =1.0):
    if splits[0] < 1:
       e0 = splits[0]*Nepochs
       e1 = splits[1]*Nepochs
    else:
        e0, e1 = splits[0], splits[1]
    if epoch<=e0:
        return floor_val
    elif epoch> e1:
        return ceil_val
    else:
        dy = ceil_val-floor_val
        dx = e1-e0
        return dy/dx*(epoch-e0)
    


def SCARF_epoch_pretraining_no_errors(dataloader,
                            model,
                            loss_fn,
                            optimizer = None,
                            device = "cpu",
                            verbose = True,
                            ):
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, _ in dataloader:
            data = data.to(device)
            emb_anchor, emb_positive = model.pretraining_forward(data)
            loss = loss_fn(emb_anchor, emb_positive)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
    
    
    epoch_loss = epoch_loss/num_batches
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss
    

def SCARF_epoch_classifier_no_errors(dataloader,
                            model,
                            loss_fn = nn.CrossEntropyLoss(),
                            optimizer = None,
                            device = "cpu",
                            verbose = True,
                            ):
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, label in dataloader:
            data = data.to(device)
            label = label.to(device)
            x_hat = model.classification_forward(data)
            loss = loss_fn(x_hat, label)
            
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()

    epoch_loss = epoch_loss/num_batches
    
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss


def update_history(epoch, train_loss, val_loss, **kwargs):
    
    history = {}
    history["epoch"] = epoch
    history["train_loss"] = train_loss
    history["validation_loss"] = val_loss
    history.update(**kwargs)
   
    return history



class EarlyStopper:

    def __init__(self, min_delta = 0.001, patience = 10):
        
        self.min_val_loss = float("inf")
        self.epochs_without_improving = 0
        self.patience = patience
        self.min_delta = min_delta

    def check_early_stopping(self, val_loss):

        if self.min_val_loss == float("inf"):
            self.min_val_loss = val_loss
            return False

        relative_improvement = (self.min_val_loss - val_loss) / self.min_val_loss
        improved = relative_improvement > self.min_delta

        if improved:
            self.min_val_loss = val_loss
            self.epochs_without_improving = 0
            return False

        else:
            self.epochs_without_improving += 1
            if self.epochs_without_improving >= self.patience:
                return True

            return False
    
    def check_best_loss(self, val_loss):
        if self.min_val_loss == float("inf"):
            return True
        return val_loss < self.min_val_loss




def SCARF_epoch_pretraining(dataloader,
                            model,
                            flux_indexes,
                            color_pairs,
                            scaler, 
                            loss_fn,
                            optimizer = None,
                            device = "cpu",
                            verbose = True,
                            flux_min = 1e-8
                            ):
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, labels, errors in dataloader:

            data = data.to(device)
            errors = errors.to(device)

            data = transform_fluxes.transform_data(data = data, 
                                                   errors = errors,
                                                   flux_indexes=flux_indexes,
                                                   color_pairs = color_pairs,
                                                   scaler = scaler, 
                                                   sample = training,
                                                   flux_min = flux_min)

            emb_anchor, emb_positive = model.pretraining_forward(data)
            loss = loss_fn(emb_anchor, emb_positive)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
    
    epoch_loss = epoch_loss/num_batches
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss


def SCARF_epoch_classifier(dataloader,
                            model,
                            flux_indexes,
                            color_pairs,
                            scaler, 
                            loss_fn = nn.CrossEntropyLoss(),
                            optimizer = None,
                            device = "cpu",
                            verbose = True,
                            flux_min = 1e-8,
                            ):
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, labels, errors in dataloader:
            
            data = data.to(device)
            labels = labels.to(device)

            if training:
                errors = errors.to(device)

            data = transform_fluxes.transform_data(data = data, 
                                                   errors = errors,
                                                   flux_indexes=flux_indexes,
                                                   color_pairs = color_pairs,
                                                   scaler = scaler, 
                                                   sample = training,
                                                   flux_min = flux_min)

            x_hat = model.classification_forward(data)
            loss = loss_fn(x_hat, labels)
            
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()

    epoch_loss = epoch_loss/num_batches
    
    if verbose:
        mode = "Train" if training else "Validation"
        
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss


def SCARF_epoch_embeddings(data, 
                           errors,
                           model,
                           flux_indexes,
                           color_pairs,
                           scaler, 
                           device = "cpu",
                           flux_min = 1e-8):
   
    data = data.to(device)
    errors = errors.to(device)
    model.eval()
    data = transform_fluxes.transform_data(data = data, 
                                        errors = errors,
                                        flux_indexes=flux_indexes,
                                        color_pairs = color_pairs,
                                        scaler = scaler, 
                                        sample = True,
                                        flux_min = flux_min)
    embeddings = model.get_embeddings(data)
    return embeddings.detach().cpu().numpy()




def AE_epoch_no_errors(dataloader,
                       model,
                       loss_fn = None,
                       optimizer = None,
                       device = "cpu",
                       verbose = True,
                       ):
    
    if loss_fn is None:
        loss_fn = nn.MSELoss()

    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, _ in dataloader:
            data = data.to(device)
            reconstruction = model(data)
            loss = loss_fn(reconstruction, data)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            epoch_loss += loss.item()
    
    
    epoch_loss = epoch_loss/num_batches
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss


def STAB_epoch_no_errors(dataloader,
                         model,
                         optimizer = None,
                         device = "cpu",
                         verbose = True):
   
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
        model.set_force_dropconnect(True)
    with context:
        for data, _ in dataloader:
            data = data.to(device)
            z1, z2, y1, y2 = model.forward(data)
            loss = stab_loss(z1, z2, y1, y2)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
    if not training:
        model.set_force_dropconnect(False)

    epoch_loss = epoch_loss/num_batches
    
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    
    return epoch_loss


def stab_loss(z1, z2, y1, y2):
    loss1 = nn.functional.cosine_similarity(y1, z2.detach(), dim = 1).mean()
    loss2 = nn.functional.cosine_similarity(y2, z1.detach(), dim = 1).mean()
    return -0.5 * (loss1 + loss2)

    
def linear_classification(X_train, y_train, X_val, y_val):

    y_train = np.asarray(y_train).ravel()
    y_val = np.asarray(y_val).ravel()

    clf = SGDClassifier()
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_val).squeeze()
    recall = recall_score(
        y_val, predictions, average=None, zero_division=0)
    precision = precision_score(
        y_val, predictions, average=None, zero_division=0)

    results = {}

    for i, (r, p) in enumerate(zip(recall, precision)):
        results[f"recall_class_{i}"] = r
        results[f"precision_class_{i}"] = p

    return results


def print_results(epoch, loss, mode = "Validation"):
    message = f"Epoch: {epoch}, {mode} loss: {loss}"
    print(message, flush = True)
  

def IOB_loss(x, xhat_all, loss_fn = nn.MSELoss(), p = None):
    if p is not None and not (0 < p < 1):
        raise ValueError(
            f"You used p = {p}, p must be either None or in (0, 1)")

    if p is None:
        loss = 0.0
        for xhat in xhat_all:
            loss = loss + loss_fn(x, xhat)

        return loss / xhat_all.shape[0]

    else:
        loss = 0.0
        weight_sum = 0.0

        for k, xhat in enumerate(xhat_all):
            coeff = ((1 - p) ** k) * p
            loss = loss + coeff * loss_fn(x, xhat)
            weight_sum = weight_sum + coeff

        return loss / weight_sum
    
def IOB_epoch(dataloader,
              model,
              optimizer = None,
              device = "cpu",
              p = None,
              verbose = True):
   
    training = optimizer is not None
    epoch_loss = 0.0
    num_batches = len(dataloader)

    if training:
        model.train()
        context = torch.enable_grad()
    else:
        model.eval()
        context = torch.no_grad()
    with context:
        for data, _ in dataloader:
            data = data.to(device)
            x_hat_all = model.forward_all(data)
            loss = IOB_loss(data, xhat_all = x_hat_all, p=p)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            epoch_loss += loss.item()

    epoch_loss = epoch_loss/num_batches
    
    if verbose:
        mode = "Train" if training else "Validation"
        print(f"{mode}: tot_loss = {epoch_loss:>7f}", flush = True)
    return epoch_loss



def logistic_classification(train_X, train_y, 
                            validation_X, validation_y,
                            seed = 26052013,
                            **kwargs,
                             ):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = make_pipeline(StandardScaler(),
                               LogisticRegression(max_iter=2000,random_state = seed))

    classifier.fit(train_X, train_y)
    predictions = classifier.predict(validation_X)
    return f1_score(validation_y,predictions,
                    zero_division=0, **kwargs)
