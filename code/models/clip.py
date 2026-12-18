import copy
import math

import torch
from torch import nn
from transformers import AutoProcessor, CLIPModel, CLIPTextModel, CLIPVisionModel
from utils.linears import CosineLinear


class Adapter_mlp(nn.Module):
    def __init__(
        self,
        mlp,
        in_dim,
        mid_dim,
        dropout=0.0,
        adapter_mode="parallel",
        adapter_scalar="0.1",
    ):
        super().__init__()

        self.mlp = mlp

        self.in_dim = in_dim
        self.mid_dim = mid_dim
        self.dropout = dropout
        self.adapter_mode = adapter_mode
        self.adapter_scalar = adapter_scalar

        self.use_adapter = True

        # Adapter scale
        if self.adapter_scalar == "learnable":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(self.adapter_scalar)

        # Adapter projection
        self.down_proj = nn.Linear(in_dim, mid_dim)  # with bias
        self.up_proj = nn.Linear(mid_dim, in_dim)  # with bias

        # Adapter activation
        self.act = nn.ReLU()

        # Adapter init
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def enable_adapter(self):
        self.use_adapter = True

    def disable_adapter(self):
        self.use_adapter = False

    def forward(self, x):

        mlp = self.mlp(x)
        if not self.use_adapter:
            return mlp

        if self.adapter_mode == "parallel":
            out = self.down_proj(x)
            out = self.act(out)
            out = nn.functional.dropout(out, p=self.dropout, training=self.training)
            out = self.up_proj(out)
            out = self.scale * out

            return mlp + out
        else:  # sequential
            out = self.down_proj(mlp)
            out = self.act(out)
            out = nn.functional.dropout(out, p=self.dropout, training=self.training)
            out = self.up_proj(out)
            out = self.scale * out

            return out


class Clip(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args

        self.pretrained_model_name_or_path = "openai/clip-vit-base-patch16"
        self.processor = AutoProcessor.from_pretrained(
            self.pretrained_model_name_or_path
        )

        clip_model = CLIPModel.from_pretrained(self.pretrained_model_name_or_path)

        self.visual_projection_linear = copy.deepcopy(clip_model.visual_projection)
        self.text_projection_linear = copy.deepcopy(clip_model.text_projection)
        self.visual_projection_linear.requires_grad_(False)
        self.text_projection_linear.requires_grad_(False)

        del clip_model

        self.network = CLIPVisionModel.from_pretrained(
            self.pretrained_model_name_or_path
        )
        self.network_out_features = self.network.config.hidden_size

        self.fc = None
        self.fc_type = None
        self.apply_fc()

        self.fc_multi = None
        self.fc_multi_type = None
        self.fc_multi_num = 0

        self.adapter_type = None

        self.lora_type = None

        self.freeze()

        self.text_features = None
        self.prepare_text_features()

    def prepare_text_features(self):

        text_model = CLIPTextModel.from_pretrained(self.pretrained_model_name_or_path)
        text_model.to(self.args.device)

        text_model.eval()
        with torch.no_grad():
            labels_text = self.args.data_manager.get_labels_text()
            inputs = self.processor(text=labels_text, return_tensors="pt", padding=True)
            inputs = {
                name: tensor.to(self.args.device) for name, tensor in inputs.items()
            }

            outputs = text_model(**inputs)
            features = outputs.pooler_output
            features = features.clone().detach().cpu()

        self.text_features = features

        del text_model

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        self.freeze()

        for name, param in self.named_parameters():
            if self.is_trainable_module_name(name):
                param.requires_grad = True

    def get_trainable_params(self):
        # params values are copied

        state_dict = {}
        for name, param in self.named_parameters():
            if self.is_trainable_module_name(name):
                state_dict[name] = param.clone().detach().cpu()

        return state_dict

    def load_trained_params(self, params):
        self.load_state_dict(params, strict=False)

    def generate_trained_params(self):
        # params values are reinitialized

        state_dict = {}
        for name, param in self.named_parameters():
            if self.is_trainable_module_name(name):
                state_dict[name] = param.clone().detach().cpu()

        Clip.init_fc_params(state_dict, fc_type=self.fc_type)
        Clip.init_fc_multi_params(state_dict, multi_fc_type=self.fc_multi_type)
        Clip.init_adapter_params(state_dict)
        Clip.init_lora_params(state_dict)

        return state_dict

    def is_trainable_module_name(self, name):

        # fc
        if self.fc and name.startswith("fc."):
            return True

        # fc multi
        if self.fc_multi and name.startswith("fc_multi."):
            return True

        # adapter
        if self.adapter_type and (".mlp.up_proj." in name or ".mlp.down_proj." in name):
            return True

        return False

    def apply_fc(self, fc_type="cosine"):
        if fc_type == "cosine":
            self.fc = CosineLinear(
                self.network_out_features, self.args.data_manager.num_labels
            )
        elif fc_type == "linear":
            self.fc = nn.Linear(
                self.network_out_features, self.args.data_manager.num_labels
            )
        else:
            raise NotImplementedError

        self.fc_type = fc_type

    def apply_multi_fc(self, num_multi_fc=4, multi_fc_type="linear"):
        num_network_layers = len(self.network.vision_model.encoder.layers)

        assert num_network_layers % num_multi_fc == 0
        num_network_layers_per_fc = num_network_layers // num_multi_fc

        self.fc_multi = nn.ModuleList([None] * num_network_layers)
        for i in range(num_network_layers):
            if (i + 1) % num_network_layers_per_fc == 0:
                if multi_fc_type == "cosine":
                    self.fc_multi[i] = CosineLinear(
                        self.network_out_features, self.args.data_manager.num_labels
                    )
                elif multi_fc_type == "linear":
                    self.fc_multi[i] = nn.Linear(
                        self.network_out_features, self.args.data_manager.num_labels
                    )
                else:
                    raise NotImplementedError

        self.fc_multi_type = multi_fc_type
        self.fc_multi_num = num_multi_fc

    def apply_adapter(self):
        for _, layer in enumerate(self.network.vision_model.encoder.layers):
            layer.mlp = Adapter_mlp(
                layer.mlp,
                in_dim=self.network.config.hidden_size,
                mid_dim=self.args.adapter_dim,
                dropout=self.args.adapter_dropout,
            )

        self.adapter_type = "mlp"

    def enable_adapter(self):
        if not self.adapter_type:
            return

        for _, layer in enumerate(self.network.vision_model.encoder.layers):
            layer.mlp.enable_adapter()

    def disable_adapter(self):
        if not self.adapter_type:
            return

        for _, layer in enumerate(self.network.vision_model.encoder.layers):
            layer.mlp.disable_adapter()

    def forward_features(self, x):
        return self.network(x).pooler_output

    def forward(self, x):
        return self.fc(self.forward_features(x))

    def forward_multi_features(self, x):
        out = self.network(x, output_hidden_states=True)
        # hidden_states: (num_layers + 1, batch_size, num_patches + 1, hidden_size)
        # hidden_states[0]: input embeddings

        layer_features = []
        for i in range(len(self.network.vision_model.encoder.layers)):
            layer_features.append(out.hidden_states[i + 1][:, 0, :])

        return {"layer_features": layer_features, "final_features": out.pooler_output}

    def forward_multi_fc(self, multi_features):
        layer_logits = []
        for i, layer_feature in enumerate(multi_features["layer_features"]):
            if self.fc_multi[i]:
                layer_logits.append(self.fc_multi[i](layer_feature))
            else:
                layer_logits.append(None)

        final_logits = self.fc(multi_features["final_features"])

        return {"layer_logits": layer_logits, "final_logits": final_logits}

    def forward_multi(self, x):
        multi_features = self.forward_multi_features(x)

        layer_logits = []
        for i, layer_feature in enumerate(multi_features["layer_features"]):
            if self.fc_multi[i]:
                layer_logits.append(self.fc_multi[i](layer_feature))
            else:
                layer_logits.append(None)

        final_logits = self.fc(multi_features["final_features"])

        return {"layer_logits": layer_logits, "final_logits": final_logits}

    @classmethod
    def is_fc_param_name(cls, name):
        patterns = ["fc."]
        return any(pattern in name for pattern in patterns)

    @classmethod
    def init_fc_params(cls, params, fc_type="cosine", set_zero=False):
        patterns = ["fc."]
        names = [
            name
            for name in params.keys()
            if any(pattern in name for pattern in patterns)
        ]

        if set_zero:
            for name in names:
                if name.endswith(".sigma"):
                    nn.init.ones_(params[name])
                else:
                    nn.init.zeros_(params[name])
            return

        if fc_type == "cosine":
            for name in names:
                if name.endswith(".weight"):
                    stdv = 1.0 / math.sqrt(params[name].size(1))
                    nn.init.uniform_(params[name], -stdv, stdv)
                elif name.endswith(".sigma"):
                    nn.init.ones_(params[name])

    @classmethod
    def is_fc_multi_param_name(cls, name):
        patterns = ["fc_multi."]
        return any(pattern in name for pattern in patterns)

    @classmethod
    def init_fc_multi_params(cls, params, multi_fc_type="linear", set_zero=False):
        patterns = ["fc_multi."]
        names = [
            name
            for name in params.keys()
            if any(pattern in name for pattern in patterns)
        ]

        if set_zero:
            for name in names:
                if name.endswith(".sigma"):
                    nn.init.ones_(params[name])
                else:
                    nn.init.zeros_(params[name])
            return

        if multi_fc_type == "cosine":
            for name in names:
                if name.endswith(".weight"):
                    stdv = 1.0 / math.sqrt(params[name].size(1))
                    nn.init.uniform_(params[name], -stdv, stdv)
                elif name.endswith(".sigma"):
                    nn.init.ones_(params[name])

    @classmethod
    def is_adapter_param_name(cls, name):
        patterns = [".mlp.up_proj.", ".mlp.down_proj."]
        return any(pattern in name for pattern in patterns)

    @classmethod
    def init_adapter_params(cls, params, set_zero=False):
        patterns = [".mlp.up_proj.", ".mlp.down_proj."]
        names = [
            name
            for name in params.keys()
            if any(pattern in name for pattern in patterns)
        ]

        if set_zero:
            for name in names:
                nn.init.zeros_(params[name])
            return

        for name in names:
            if name.endswith(".weight"):
                nn.init.kaiming_uniform_(params[name], a=math.sqrt(5))
            elif name.endswith(".bias"):
                nn.init.zeros_(params[name])

    @classmethod
    def init_lora_params(cls, params, set_zero=False):
        names = [name for name in params.keys() if ".lora_" in name]

        if set_zero:
            for name in names:
                nn.init.zeros_(params[name])
            return

        for name in names:
            if ".lora_A" in name:
                nn.init.kaiming_uniform_(params[name], a=math.sqrt(5))
            elif ".lora_B" in name:
                nn.init.zeros_(params[name])


class DualClip(Clip):
    def __init__(self, args):
        super().__init__(args)

        self.network_out_features = 2 * self.network_out_features

        self.apply_fc()

        self.freeze()

    def forward_features(self, x, return_single=False):
        out1 = super().forward_features(x)
        if return_single:
            return out1

        self.disable_adapter()
        self.disable_lora()
        out2 = super().forward_features(x)
        self.enable_adapter()
        self.enable_lora()

        out = torch.cat([out1, out2], dim=1)

        return out

    def forward_multi_features(self, x, return_single=False):
        out1 = super().forward_multi_features(x)
        if return_single:
            return out1

        self.disable_adapter()
        self.disable_lora()
        out2 = super().forward_multi_features(x)
        self.enable_adapter()
        self.enable_lora()

        layer_features = []
        for i in range(len(out1["layer_features"])):
            layer_features.append(
                torch.cat([out1["layer_features"][i], out2["layer_features"][i]], dim=1)
            )

        final_features = torch.cat(
            [out1["final_features"], out2["final_features"]], dim=1
        )

        return {"layer_features": layer_features, "final_features": final_features}
