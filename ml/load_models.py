import os
from ml import models_library
import torch 




def load_model(config, 
               model_filename = "",
               model_type = "",
               load_params = True,
               save_directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/saved_models"),
               min_values = None,
               max_values = None,
               device = "cpu",
               ):
    
    available_models = ["SCARF", "VAE", "AE", "STAB", "IOB"]
    
    model_type = config.get("model", model_type).upper()
    if not model_type in available_models:
        raise KeyError("model_type not recognized")
    
    if model_type == "SCARF":
        
        min_values = min_values or -torch.ones(config["input_dim"])
        max_values = max_values  or torch.ones(config["input_dim"])

        model = models_library.SCARF(
              input_dim = config["input_dim"],
              features_low = min_values,
              features_high = max_values,
              encoder_output_dim =  config["encoder_output_dim"],
              pre_train_head_output_dim = config["pre_train_head_output_dim"],
              class_head_output_dim = config["class_head_output_dim"],
              encoder_hidden_dims = config["encoder_hidden_dims"],
              pre_train_head_hidden_dims =  config["pre_train_head_hidden_dims"],
              class_head_hidden_dims = config["class_head_hidden_dims"],
              corruption_rate = config["corruption_rate"],
              dropout = config["dropout"],
              input_dropout = config["input_dropout"],
              batch_norm = config["batch_norm"])
    
    elif model_type == "AE":
        model = models_library.AE(
                  input_dim = config["input_dim"],
                  latent_dim=config["latent_dim"],
                  hidden_dims=config["hidden_dims"],
                  dropout = config["dropout"],
                  input_dropout = config["input_dropout"],
                  batch_norm = config["batch_norm"]).to(device)
    
    elif model_type == "STAB":
        model = models_library.STAB(
                                input_dim = config["input_dim"],
                                encoder_output_dim =  config["encoder_output_dim"],
                                encoder_hidden_dims = config["encoder_hidden_dims"],
                                predictor_hidden_dims = config["predictor_hidden_dims"],
                                dropconnect = config["dropconnect"],
                                batch_norm = config["batch_norm"]
                                )
    elif model_type == "IOB":
        model  = models_library.IOB(input_dim = config["input_dim"],
                                latent_dim=config["latent_dim"],
                                hidden_dims=config["hidden_dims"],
                                dropout = config["dropout"],
                                input_dropout = config["input_dropout"],
                                batch_norm = config["batch_norm"])
    model = model.to(device)
    if load_params:
        state_dict = torch.load(os.path.join(save_directory,model_filename + ".pt"), map_location=device, weights_only = True)
        model.load_state_dict(state_dict)
    
    return model
        

        
        

