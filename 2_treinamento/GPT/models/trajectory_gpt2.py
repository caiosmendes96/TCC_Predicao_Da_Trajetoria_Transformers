"""
trajectory_gpt2.py

Versão compatível com versões atuais do Hugging Face Transformers.

O projeto original utilizava uma cópia antiga da implementação do GPT-2,
com o positional embedding interno removido.

Nesta versão utilizamos o GPT2Model atual do Hugging Face e mantemos
o positional embedding interno permanentemente zerado.

Assim, a informação temporal continua sendo adicionada externamente
pelo embed_timestep existente em GPT/models/transformer.py.
"""

import torch
import torch.nn as nn

from transformers import GPT2Model as HuggingFaceGPT2Model


class GPT2Model(HuggingFaceGPT2Model):

    def __init__(self, config):

        # ----------------------------------------------------
        # Durante o treinamento de trajetória não precisamos
        # armazenar o KV cache do GPT-2.
        # ----------------------------------------------------
        config.use_cache = False

        super().__init__(config)

        # ----------------------------------------------------
        # IMPORTANTE
        #
        # O código original do artigo removeu o positional
        # embedding interno do GPT-2.
        #
        # O GPT-2 moderno possui:
        #
        # self.wpe = positional embeddings
        #
        # Zeramos esses embeddings e impedimos que sejam
        # atualizados durante o treinamento.
        #
        # Dessa forma:
        #
        # entrada =
        # image_embedding + timestep_embedding
        #
        # igual à ideia implementada pelos autores.
        # ----------------------------------------------------

        with torch.no_grad():

            self.wpe.weight.zero_()

        self.wpe.weight.requires_grad = False


    # ========================================================
    # COMPATIBILIDADE COM O PROJETO ORIGINAL
    # ========================================================

    def set_layers(self, num_layers):

        """
        Mantém compatibilidade com a função existente na
        implementação original.

        Permite limitar a quantidade de blocos GPT-2 usados.
        """

        if num_layers is None:
            return

        if not 1 <= num_layers <= len(self.h):

            raise ValueError(
                f"num_layers deve estar entre 1 "
                f"e {len(self.h)}, recebido: {num_layers}"
            )

        self.h = nn.ModuleList(
            list(self.h)[:num_layers]
        )

        self.config.n_layer = num_layers