import torch
import torch.nn as nn
import torchvision
import transformers

from GPT.models.model import TrajectoryModel
from GPT.models.trajectory_gpt2 import GPT2Model


class Transformer(TrajectoryModel):

    def __init__(
        self,
        state_dim,
        act_dim,
        hidden_size,
        max_length=None,
        max_ep_len=4096,
        **kwargs
    ):

        super().__init__(
            state_dim,
            act_dim,
            max_length=max_length
        )


        self.act_dim = act_dim

        self.hidden_size = hidden_size


        # ====================================================
        # CONFIGURAÇÃO GPT-2
        # ====================================================

        config = transformers.GPT2Config(

            # Não utilizamos tokens de linguagem
            vocab_size=1,

            n_embd=hidden_size,

            **kwargs
        )


        # ====================================================
        # TRANSFORMER TEMPORAL
        # ====================================================

        self.transformer = GPT2Model(
            config
        )


        # ====================================================
        # DENSENET121
        #
        # Embedding das imagens
        # ====================================================

        try:

            # torchvision moderno

            weights = (
                torchvision.models
                .DenseNet121_Weights
                .DEFAULT
            )

            densenet = (
                torchvision.models
                .densenet121(
                    weights=weights
                )
            )

        except Exception:

            # Compatibilidade com torchvision antigo

            densenet = (
                torchvision.models
                .densenet121(
                    pretrained=True
                )
            )


        # Removemos o classifier final.
        #
        # DenseNet passa a funcionar como extrator
        # de características.

        self.embed_color = nn.Sequential(
            *list(
                densenet.children()
            )[:-1]
        )


        # ====================================================
        # REDE DE EMBEDDING
        #
        # Arquitetura mantida de acordo com o projeto original.
        # ====================================================

        self.embed_state = nn.Sequential(

            nn.BatchNorm2d(1024),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                1024,
                512,
                kernel_size=(3, 5),
                stride=1,
                bias=False
            ),

            nn.BatchNorm2d(512),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                512,
                256,
                kernel_size=(3, 5),
                stride=1,
                bias=False
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                256,
                hidden_size,
                kernel_size=2,
                stride=1,
                bias=False
            )
        )


        # ====================================================
        # EMBEDDING TEMPORAL
        #
        # Esse embedding substitui o positional embedding
        # interno do GPT-2.
        # ====================================================

        self.embed_timestep = nn.Embedding(
            max_ep_len,
            hidden_size
        )


        # ====================================================
        # EMBEDDING DA AÇÃO / TRAJETÓRIA
        # ====================================================

        self.embed_action = nn.Linear(
            act_dim,
            hidden_size
        )


        # Normalização antes do Transformer

        self.embed_ln = nn.LayerNorm(
            hidden_size
        )


        # ====================================================
        # CABEÇA DE REGRESSÃO
        # ====================================================

        self.predict_action = nn.Linear(
            hidden_size,
            act_dim
        )


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        states,
        actions,
        timesteps,
        attention_mask=None
    ):

        # ----------------------------------------------------
        # states:
        #
        # [batch,
        #  sequence,
        #  channels,
        #  height,
        #  width]
        # ----------------------------------------------------

        batch_size = states.shape[0]

        seq_length = states.shape[1]

        channels = states.shape[2]

        height = states.shape[3]

        width = states.shape[4]


        # ====================================================
        # TRANSFORMAR SEQUÊNCIA DE IMAGENS EM BATCH
        # ====================================================

        states = states.reshape(
            -1,
            channels,
            height,
            width
        )


        # ====================================================
        # DENSENET
        # ====================================================

        color_embeddings = (
            self.embed_color(
                states
            )
        )


        # ====================================================
        # EMBEDDING DAS IMAGENS
        # ====================================================

        state_embeddings = (
            self.embed_state(
                color_embeddings
            )
        )


        # Esperamos algo equivalente a:
        #
        # [batch * sequence,
        #  hidden_size,
        #  1,
        #  1]

        state_embeddings = (
            state_embeddings
            .reshape(
                batch_size,
                seq_length,
                self.hidden_size
            )
        )


        # ====================================================
        # EMBEDDING DA TRAJETÓRIA
        # ====================================================

        action_embeddings = (
            self.embed_action(
                actions
            )
        )


        # ====================================================
        # TIMESTEP EMBEDDING
        # ====================================================

        time_embeddings = (
            self.embed_timestep(
                timesteps
            )
        )


        # ====================================================
        # CONSTRUIR SEQUÊNCIA
        #
        # 10 imagens + 1 token da ação
        #
        # [s1 s2 s3 ... s10 action]
        # ====================================================

        stacked_inputs = torch.cat(

            (
                state_embeddings,
                action_embeddings
            ),

            dim=1
        )


        # ====================================================
        # ADICIONAR INFORMAÇÃO TEMPORAL
        # ====================================================

        if (
            time_embeddings.shape[1]
            != stacked_inputs.shape[1]
        ):

            raise ValueError(

                f"Quantidade de timesteps "
                f"({time_embeddings.shape[1]}) "
                f"diferente da sequência "
                f"({stacked_inputs.shape[1]})."

            )


        stacked_inputs = (
            stacked_inputs
            + time_embeddings
        )


        stacked_inputs = (
            self.embed_ln(
                stacked_inputs
            )
        )


        # ====================================================
        # GPT-2
        #
        # Não usamos input_ids.
        #
        # Os embeddings vêm diretamente das imagens.
        # ====================================================

        transformer_outputs = (
            self.transformer(

                inputs_embeds=
                    stacked_inputs,

                attention_mask=
                    attention_mask,

                return_dict=True
            )
        )


        x = (
            transformer_outputs
            .last_hidden_state
        )


        # ====================================================
        # PREDIÇÃO
        #
        # Mantemos o comportamento do projeto original:
        #
        # x[:, -2]
        #
        # Isso corresponde ao último estado de imagem,
        # antes do token de ação.
        # ====================================================

        action_preds = (
            self.predict_action(
                x[:, -2]
            )
        )


        return action_preds


    # ========================================================
    # INFERÊNCIA
    # ========================================================

    def get_action(
        self,
        states,
        actions,
        timesteps,
        **kwargs
    ):

        states = states.unsqueeze(0)


        actions = actions.reshape(
            1,
            -1,
            self.act_dim
        )


        timesteps = timesteps.reshape(
            1,
            -1
        )


        attention_mask = torch.ones(

            (
                1,
                self.max_length
            ),

            dtype=torch.long,

            device=states.device
        )


        action_preds = self.forward(

            states,

            actions,

            timesteps,

            attention_mask=
                attention_mask,

            **kwargs
        )


        return action_preds[0]