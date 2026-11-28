import os
from prettytable import PrettyTable
import torch
from einops import rearrange
import transformers
from transformers import AutoTokenizer, LlamaConfig, LlamaModel, LlamaForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.masking_utils import create_causal_mask
from transformer_autoencoder import AbbreviatedModel
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class NonInvertibleTransformer(nn.Module):
       
    def __init__(self, 
        n_vocab, 
        dim, 
        split_model, 
        inversion_decoder, 
        clm_head=None, 
        inversion_head=None, 
        tokenized_length=512, 
        freeze_decoders=True, 
        noise_embeddings=False,
        overfit_target=None,
        clm_loss_only=False
        ):
        super().__init__()
        self.inversion_decoder = inversion_decoder
        # inversion model is frozen here, trained elsewhere
        for _, param in self.inversion_decoder.named_parameters():
            param.requires_grad = False

        self.cel = nn.CrossEntropyLoss()
        self.tokenized_length = tokenized_length
        self.dim = dim

        self.n_vocab = n_vocab
        self.noise_embeddings=noise_embeddings
        self.inversion_head=inversion_head
        self.split_model = split_model
        
        # specify pretrained causal lm head and freeze weights
        self.clm_head = clm_head
        self.clm_loss_only = clm_loss_only

    def forward(self, input_ids, labels=None, attention_mask=None):
        x = input_ids.to(device)
        labels = labels.to(device)
        split_hidden_states, final_hidden_states = self.split_model(input_ids=x)

        encoder_embedding = split_hidden_states # dim=[batch, token, hidden]

        if isinstance(self.inversion_decoder, AbbreviatedModel):
            inverted_output = self.inversion_decoder(encoder_embedding)
        else:
            inverted_output = self.inversion_decoder(inputs_embeds=encoder_embedding)

        clm_output = self.clm_head(final_hidden_states)
        clm_output = rearrange(clm_output, 'b t e -> b e t')
        shift_logits = clm_output[..., :-1].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        if labels is not None:
            clm_loss = self.cel(shift_logits, shift_labels) # we want to minimize CEL for CLM
            inversion_loss = self.cel(inverted_output, labels)  # we want to maximize CEL for inversion

        else:
            clm_loss = 0    
            inversion_loss = 0

        if self.clm_loss_only:
            return clm_loss, encoder_embedding
        else:
            return clm_loss, inversion_loss, encoder_embedding



class NonInvertibleMixer(nn.Module):
       
    def __init__(self, 
        n_vocab, 
        dim, 
        split_model, 
        inversion_decoder, 
        clm_head=None, 
        tokenized_length=512, 
        freeze_decoders=True, 
        clm_loss_only=False
        ):
        super().__init__()
        self.inversion_decoder = inversion_decoder # mixer decoder stack
        # inversion model is frozen here, trained elsewhere
        for _, param in self.inversion_decoder.named_parameters():
            param.requires_grad = False

        self.cel = nn.CrossEntropyLoss()
        self.tokenized_length = tokenized_length
        self.dim = dim

        self.n_vocab = n_vocab
        self.split_model = split_model
        
        self.clm_loss_only = clm_loss_only

    def forward(self, input_ids, labels=None, attention_mask=None):
        x = input_ids.to(device).to(torch.long)
        labels = labels.to(device).to(torch.long)
        clm_loss, split_hidden_states, logits = self.split_model(input_ids=x, labels=labels)

        encoder_embedding = split_hidden_states # dim=[batch, token, hidden]
        _, inverted_logits = self.inversion_decoder(inputs_embeds=encoder_embedding)

        if labels is not None:
            inversion_loss = self.cel(inverted_logits, labels)  # we want to maximize CEL for inversion

        else:
            clm_loss = 0
            inversion_loss = 0

        if self.clm_loss_only:
            return clm_loss, encoder_embedding
        else:
            return clm_loss, inversion_loss, encoder_embedding



class ParallelNoninvertibleModel(nn.Module):
       
    def __init__(self, 
        n_vocab, 
        dim, 
        provider_model, 
        inversion_decoder, 
        inversion_head=None, 
        clm_head=None, 
        tokenized_length=512, 
        freeze_decoders=True, 
        clm_loss_only=False,
        parallel_encoder=None,
        unified_decoder=None,
        unified_encoder=None,
        n_tokens_obfuscated=None,
        random_secrecy=False,
        no_provider_modules=False,
        compress_provider_factor=1,
        route_method='embedding_split',
        mask_secret_tokens=False,
        embeddings_to_unroll=1
    ):
        super().__init__()
        self.cel = nn.CrossEntropyLoss()
        self.tokenized_length = tokenized_length
        if n_tokens_obfuscated is not None:
            self.obfuscate_first_n = n_tokens_obfuscated
            self.obfuscated_tokens = torch.arange(n_tokens_obfuscated)
        self.random_secrecy = random_secrecy
        self.n_tokens_obfuscated = n_tokens_obfuscated

        self.dim = dim
        self.inversion_head = nn.Linear(dim, n_vocab)
        self.clm_head = nn.Linear(dim, n_vocab)

        self.inversion_decoder = inversion_decoder
        
        self.n_vocab = n_vocab
        self.clm_head = nn.Linear(dim, n_vocab)
        self.dim = dim

        self.clm_loss_only = clm_loss_only
        # for parallel modeling
        self.unified_encoder = unified_encoder # LlamaModel
        self.parallel_encoder = parallel_encoder # LlamaModel 
        self.unified_decoder = unified_decoder # LlamaModel
        self.provider_model = provider_model
        self.no_provider_modules = no_provider_modules
        if route_method == 'no_info':
            self.provider_wte = nn.Embedding(n_vocab, dim)

        for _, param in self.inversion_decoder.named_parameters():
            param.requires_grad = False # will be updated if trained
        for _, param in self.parallel_encoder.named_parameters():
            param.requires_grad = True
        for _, param in self.unified_decoder.named_parameters():
            param.requires_grad = True
        for _, param in self.unified_encoder.named_parameters():
            param.requires_grad = True

        self.encoder_dim = self.unified_encoder.config.hidden_size
        self.unified_decoder_dim = self.unified_decoder.config.hidden_size
        self.clm_head = nn.Linear(self.unified_decoder_dim, n_vocab) # TODO: replace overwrite here
        self.route_method = route_method
        if self.route_method == 'unroll_embedding':
            self.unroll_projection = nn.Linear(self.encoder_dim//2, self.encoder_dim)
        self.provider_emb_compression = compress_provider_factor
        if self.provider_emb_compression > 1:
            self.in_provider_proj = nn.Linear(dim, dim//self.provider_emb_compression)
            self.out_provider_proj = nn.Linear(dim//self.provider_emb_compression, dim)
        self.mask_secret_tokens = mask_secret_tokens

        self.provider_in_proj = None
        self.provider_out_proj = None
        encoder_dim = self.unified_encoder.config.hidden_size
        if self.unified_encoder.config.hidden_size != self.provider_model.config.hidden_size:
            self.provider_in_proj = nn.Linear(self.unified_encoder.config.hidden_size, self.provider_model.config.hidden_size)

        if self.provider_model.config.hidden_size != self.unified_decoder.config.hidden_size:
            self.provider_out_proj = nn.Linear(self.provider_model.config.hidden_size, self.unified_decoder.config.hidden_size)

        
        self.embeddings_to_unroll = embeddings_to_unroll
        self.provider_in_proj = None
        self.provider_out_proj = None
        if self.unified_encoder.config.hidden_size != self.provider_model.config.hidden_size:
            self.provider_in_proj = nn.Linear(self.unified_encoder.config.hidden_size, self.provider_model.config.hidden_size)

        if self.provider_model.config.hidden_size != self.unified_decoder.config.hidden_size:
            self.provider_out_proj = nn.Linear(self.provider_model.config.hidden_size, self.unified_decoder.config.hidden_size)

        
    def unroll_embedding(self, embedding):
        embedding_stack = []
        # sliding window unroll over hidden dim
        for i in range(self.obfuscate_first_n):
            i %= self.encoder_dim
            sliding_window = embedding[..., i:i+self.encoder_dim//2]
            if i+self.encoder_dim//2 > self.encoder_dim:
                residual = i+self.encoder_dim//2 - self.encoder_dim 
                # loop around to first index
                sliding_window = torch.cat((sliding_window, embedding[..., :residual]), dim=2)
            embedding_stack.append(sliding_window)
        embedding = torch.cat(embedding_stack, dim=1)
        embedding = self.unroll_projection(embedding)
        return embedding

    def mask_obfuscated_tokens(self, embeddings):
        mask_embedding = torch.zeros((embeddings.shape[0], self.obfuscate_first_n, embeddings.shape[1])).to(embeddings.dtype).to(embeddings.device)
        embeddings[:, :self.obfuscate_first_n, :] = mask_embedding # [b t e]
        return embeddings

    def forward(self, input_ids, labels=None, attention_mask=None):
        x = input_ids.to(device)
        if self.random_secrecy:
            self.obfuscated_tokens = torch.randperm(x.shape[1])[:self.n_tokens_obfuscated]
        self.obfuscated_tokens = self.obfuscated_tokens.to(x.dtype).to(x.device)

        encoder_outputs = self.unified_encoder(input_ids=x, attention_mask=attention_mask).last_hidden_state # shape [b t e]
        client_input = encoder_outputs
        if self.route_method == 'embedding_split':
            secret_provider_input = encoder_outputs # copy encoder_outputs
            if self.provider_emb_compression > 1:
                secret_provider_input = self.out_provider_proj(self.in_provider_proj(secret_provider_input)).to(encoder_outputs.dtype)
            provider_input = encoder_outputs # provider input is assigned to the unified encoder output
            # mask for obfuscated tokens
            mask = torch.zeros(encoder_outputs.shape, dtype=torch.bool, device=encoder_outputs.device)
            mask[:, self.obfuscated_tokens, :] = True
            # secret token index embeddings are swapped for secret embeddings
            provider_input = torch.where(mask == True, secret_provider_input, provider_input).to(encoder_outputs.dtype).to(encoder_outputs.device) # provider_input[:, self.obfuscated_tokens, :] = secret_provider_input
        elif self.route_method == 'no_info':
            client_input = encoder_outputs
            provider_input = self.provider_wte(x)

        elif self.route_method == 'unroll_embedding':
            assert not self.random_secrecy, 'Random secrecy not implemented with unrolled embeddings'
            # unroll last obfuscated embedding and concat with all others
            unrolled_embedding = torch.zeros((client_input.shape[0], self.obfuscate_first_n, client_input.shape[2])).to(client_input.device).to(client_input.dtype)
            for m in range(self.embeddings_to_unroll):
                unrolled_embedding += self.unroll_embedding(encoder_outputs[:, self.obfuscate_first_n-(m+1), :].unsqueeze(1))
            provider_input = torch.cat((unrolled_embedding, encoder_outputs[:, self.obfuscated_tokens, :]), dim=1)

        if self.provider_in_proj is not None:
            provider_input = self.provider_in_proj(provider_input)

        if self.mask_secret_tokens:
            provider_input = self.mask_obfuscated_tokens(provider_input)

        provider_output = self.provider_model(inputs_embeds=provider_input).last_hidden_state

        if self.provider_out_proj is not None:
            provider_output = self.provider_out_proj(provider_output)

        inverter_input = provider_input # [b t e], all provider inputs need to be used for inversion tests
        inverted_output = self.inversion_decoder(inputs_embeds=inverter_input) # returns logits, not last hidden state

        parallel_x = self.parallel_encoder(inputs_embeds=client_input).last_hidden_state
        if self.provider_out_proj is not None:
            provider_output = self.provider_out_proj(provider_output)

        if self.no_provider_modules:
            combined_output = parallel_x # omits the provider modules, negative control
        else:
            combined_output = parallel_x + provider_output

        clm_x = self.unified_decoder(inputs_embeds=combined_output).last_hidden_state

        output = self.clm_head(clm_x)
        output = rearrange(output, 'b t e -> b e t')

        if labels is not None:
            if not self.random_secrecy:
                shift_logits = output[..., self.obfuscate_first_n:-1]
                shift_labels = labels.to(device)[..., self.obfuscate_first_n+1:]
            else:
                shift_logits = output[..., :-1]
                shift_labels = labels.to(device)[..., 1:]
            #print (self.obfuscated_tokens, inverted_output.shape, labels.shape) 
            #print (shift_logits.shape, shift_labels.shape)
            clm_loss = self.cel(shift_logits, shift_labels)
            inversion_loss = self.cel(inverted_output[..., self.obfuscated_tokens], labels[..., self.obfuscated_tokens])
        else:
            clm_loss = 0
            inversion_loss = 0
        
        if self.clm_loss_only:
            return clm_loss, encoder_embedding
        else:
            return clm_loss, inversion_loss, inverter_input


class DualRootParallelModel(nn.Module):
       
    def __init__(self, 
        n_vocab, 
        dim, 
        provider_model, 
        inversion_decoder, 
        inversion_head=None, 
        clm_head=None, 
        tokenized_length=512, 
        freeze_decoders=True, 
        clm_loss_only=False,
        parallel_encoder=None,
        secret_encoder=None,
        provider_encoder=None,
        unified_decoder=None,
        n_tokens_obfuscated=None,
        no_provider_modules=False,
        compress_secret_factor=1,
        unroll_secret_embedding=False,
        mask_secret_tokens=False
    ):
        super().__init__()
        self.cel = nn.CrossEntropyLoss()
        self.tokenized_length = tokenized_length
        if not n_tokens_obfuscated:
            self.obfuscate_first_n = self.tokenized_length
        else:
            self.obfuscate_first_n = n_tokens_obfuscated

        self.dim = dim
        self.clm_head = clm_head
        self.inversion_head = nn.Linear(dim, n_vocab)
        self.clm_head = nn.Linear(dim, n_vocab)

        self.inversion_decoder = inversion_decoder
        
        self.n_vocab = n_vocab
        self.clm_head = nn.Linear(dim, n_vocab)
        self.dim = dim

        self.clm_loss_only = clm_loss_only
        # for parallel modeling
        self.secret_encoder = secret_encoder # LlamaModel
        self.parallel_encoder = parallel_encoder # LlamaModel 
        self.unified_decoder = unified_decoder # LlamaModel
        self.provider_model = provider_model
        self.no_provider_modules = no_provider_modules

        for _, param in self.inversion_decoder.named_parameters():
            param.requires_grad = False # inversion decoder is trained elsewhere

        for _, param in self.parallel_encoder.named_parameters():
            param.requires_grad = True
        for _, param in self.unified_decoder.named_parameters():
            param.requires_grad = True
        for _, param in self.provider_model.named_parameters():
            param.requires_grad = True

        self.unroll_secret_embedding = unroll_secret_embedding
        if self.unroll_secret_embedding:
            self.unroll_projection = nn.Linear(dim//2, dim)

        self.secret_emb_compression = compress_secret_factor
        if self.secret_emb_compression > 1:
            self.in_secret_proj = nn.Linear(dim, dim//self.secret_emb_compression)
            self.out_secret_proj = nn.Linear(dim//self.secret_emb_compression, dim)

        self.mask_secret_tokens = mask_secret_tokens
        
    def unroll_embedding(self, embedding):
        embedding_stack = []
        # sliding window unroll over hidden dim
        for i in range(self.obfuscate_first_n):
            i %= self.dim
            sliding_window = embedding[..., i:i+self.dim//2]
            if i+self.dim//2 > self.dim:
                residual = i+self.dim//2 - self.dim 
                # loop around to first index
                sliding_window = torch.cat((sliding_window, embedding[..., :residual]), dim=2)
            embedding_stack.append(sliding_window)
        embedding = torch.cat(embedding_stack, dim=1)
        embedding = self.unroll_projection(embedding)
        return embedding

    def mask_obfuscated_tokens(self, embeddings):
        mask_embedding = torch.zeros((embeddings.shape[0], self.obfuscate_first_n, embeddings.shape[1])).to(embeddings.dtype).to(embeddings.device)
        embeddings[:, :self.obfuscate_first_n-1, :] = mask_embedding # [b t e]
        return embeddings

    def forward(self, input_ids, labels=None, attention_mask=None):
        x = input_ids.to(device)
        secret_embedding = self.secret_encoder(input_ids=x[:, :self.obfuscate_first_n], attention_mask=attention_mask).last_hidden_state # shape [b t e]
        client_embedding = self.parallel_encoder(input_ids=x, attention_mask=attention_mask).last_hidden_state # [b t e]

        if self.unroll_secret_embedding:
            # unroll last obfuscated embedding and concat with all others
            unrolled_embedding = self.unroll_embedding(secret_embedding[:, self.obfuscate_first_n-1, :].unsqueeze(1))
            secret_embedding = unrolled_embedding

        if self.secret_emb_compression > 1:
            secret_embedding = self.out_secret_proj(self.in_secret_proj(secret_embedding[:, :self.obfuscate_first_n, :]))

        if self.mask_secret_tokens:
            prefix_mask = torch.zeros((input_ids.shape[0], self.obfuscate_first_n)).to(input_ids.device).to(input_ids.dtype)
            if attention_mask:
                attention_mask[:, :self.obfuscate_first_n] = prefix_mask
            else:
                attention_mask = torch.cat((prefix_mask, torch.ones((input_ids.shape[0], input_ids.shape[1]-self.obfuscate_first_n)).to(input_ids.device).to(input_ids.dtype)), dim=-1)
            secret_embedding = torch.zeros(secret_embedding.shape).to(secret_embedding.device).to(secret_embedding.dtype)

        # assemble the provider input
        nonsecret_tokens = x[:, self.obfuscate_first_n:]
        nonsecret_token_embeds = self.provider_model.embed_tokens(nonsecret_tokens)
        provider_input = torch.cat((secret_embedding, nonsecret_token_embeds), dim=1)

        provider_output = self.provider_model(inputs_embeds=provider_input, attention_mask=attention_mask).last_hidden_state
        
        # inverter input
        inverter_input = secret_embedding
        inverted_output = self.inversion_decoder(inputs_embeds=inverter_input) # returns logits, not last hidden state

        if self.no_provider_modules:
            combined_output = client_embedding # omits the provider modules, negative control
        else:
            combined_output = client_embedding + provider_output

        clm_x = self.unified_decoder(inputs_embeds=combined_output).last_hidden_state

        output = self.clm_head(clm_x)
        output = rearrange(output, 'b t e -> b e t')

        if labels is not None:
            shift_logits = output[..., self.obfuscate_first_n:-1]
            shift_labels = labels.to(device)[..., self.obfuscate_first_n+1:]
            clm_loss = self.cel(shift_logits, shift_labels)
            inversion_loss = self.cel(inverted_output, labels[:, :self.obfuscate_first_n])
        else:
            clm_loss = 0
            inversion_loss = 0
        
        if self.clm_loss_only:
            return clm_loss, encoder_embedding
        else:
            return clm_loss, inversion_loss, inverter_input
