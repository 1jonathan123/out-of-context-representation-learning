import torch
import numpy as np
import math


def create(base, actual_existing_tokens, new_tokens_number):
    class ModelWithNewTokens(base):
    
        @staticmethod
        def calculate_average_norm(tensor2d):
            return np.mean(np.linalg.norm(tensor2d.detach(), axis=1))
        
        def create_embeddings(self, dim, mean):
            tensor = torch.randn((new_tokens_number, dim)) * (mean / math.sqrt(dim))

            return torch.nn.Parameter(tensor.cuda(), requires_grad=True)
        
        def late_init(self):
            #self.config.vocab_size = actual_existing_tokens
        
            self.config.vocab_size += new_tokens_number

            self.do_update = True

            assert type(self.get_output_embeddings()) is torch.nn.Linear
            assert self.get_output_embeddings().bias is None

            self.old_input_embeddings = torch.nn.Parameter(self.get_input_embeddings().weight.data)
            self.old_output_embeddings = torch.nn.Parameter(self.get_output_embeddings().weight.data)

            self.same_input_output = torch.all(self.old_input_embeddings == self.old_output_embeddings)

            print("output is input" if self.same_input_output else "output is NOT input")

            self.mean_input_embeddings = ModelWithNewTokens.calculate_average_norm(self.old_input_embeddings.cpu())
            self.mean_output_embeddings = ModelWithNewTokens.calculate_average_norm(self.old_output_embeddings.cpu())

            self.new_input_embeddings = self.create_embeddings(self.old_input_embeddings.size(1), self.mean_input_embeddings)
            self.new_output_embeddings = self.create_embeddings(self.old_output_embeddings.size(1), self.mean_output_embeddings)

            if new_tokens_number > 0:
                assert 0.5 * self.mean_input_embeddings < ModelWithNewTokens.calculate_average_norm(self.new_input_embeddings.cpu()) < 2 * self.mean_input_embeddings
                assert 0.5 * self.mean_output_embeddings < ModelWithNewTokens.calculate_average_norm(self.new_output_embeddings.cpu()) < 2 * self.mean_output_embeddings

            if self.same_input_output:
                self.new_output_embeddings = self.new_input_embeddings

            self.update()

        def update(self):
            self.get_input_embeddings().__dict__['weight'] = torch.cat(
                (self.old_input_embeddings, self.new_input_embeddings))
            self.get_output_embeddings().__dict__['weight'] = torch.cat(
                (self.old_output_embeddings, self.new_output_embeddings))

        def forward(self,
            input_ids = None,
            attention_mask = None,
            position_ids = None,
            past_key_values = None,
            inputs_embeds = None,
            labels = None,
            use_cache = None,
            output_attentions = None,
            output_hidden_states = None,
            return_dict = None,
            cache_position = None,
            num_logits_to_keep = 0,):

            if self.do_update:
                self.update()
            
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, 
                                   inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states, 
                                   return_dict=return_dict, cache_position=cache_position)


    return ModelWithNewTokens