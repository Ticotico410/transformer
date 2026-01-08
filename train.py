import warnings
from tqdm import tqdm
from pathlib import Path
from datasets import load_dataset
from transformer.Transformer import Transformer
from dataset import BilingualDataset, causal_mask
from config import get_config, get_weights_file_path

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import random_split, DataLoader

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace


def greedy_decode(model, src, src_mask, tokenizer_src, tokenizer_trg, max_len, device):
    sos_idx = tokenizer_trg.token_to_id('[SOS]')
    eos_idx = tokenizer_trg.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every token we get from the decoder
    encoder_output = model.encoder(src, src_mask)

    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(src).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break
        
        # Build mask for the target (decoder input)
        # causal_mask returns [1, size, size] boolean mask, need to expand to [1, 1, size, size] for batch dimension
        causal = causal_mask(decoder_input.size(1))  # [1, T, T] boolean
        decoder_mask = causal.unsqueeze(0).int().type_as(src).to(device)  # [1, 1, T, T]

        # Calculate the output of the decoder
        out = model.decoder(decoder_input, encoder_output, src_mask, decoder_mask)

        # Get the next token
        prob = model.out(out[:, -1])  # [1, trg_vocab_size]

        # Select the token with the maximum probability (greedy decoding)
        _, next_word = torch.max(prob, dim=-1)
        decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(src).fill_(next_word.item()).to(device)], dim=1)

        if next_word.item() == eos_idx:
            break

    return decoder_input.squeeze(0)

def run_validation(model, val_ds, tokenizer_src, tokenizer_trg, max_len, device, print_msg, global_state, writer, num_examples=2):
    model.eval()
    count = 0

    # Size of the context window (just use a default value)
    console_width = 80

    with torch.no_grad():
        for batch in val_ds:
            encoder_input = batch['encoder_input'].to(device)  # (B, T) or (T,)
            decoder_input = batch['decoder_input'].to(device)  # (B, T) or (T,)
            
            # Ensure batch dimension exists
            if encoder_input.dim() == 1:
                encoder_input = encoder_input.unsqueeze(0)  # (1, T)
            if decoder_input.dim() == 1:
                decoder_input = decoder_input.unsqueeze(0)  # (1, T)

            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            # Get encoder_mask from batch or create it
            if 'encoder_mask' in batch:
                encoder_mask = batch['encoder_mask'].to(device)  # (1, 1, T) or (B, 1, 1, T)
                # Ensure correct shape: [B, 1, 1, T]
                if encoder_mask.dim() == 3:
                    encoder_mask = encoder_mask.unsqueeze(0)  # (1, 1, 1, T)
            else:
                encoder_mask = model.make_src_mask(encoder_input)  # (1, 1, 1, T)

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_trg, max_len, device)

            source_text = batch['src_text'][0]
            target_text = batch['trg_text'][0]
            
            # Convert model output to list of token IDs
            model_out_ids = model_out.detach().cpu().tolist()
            model_out_text = tokenizer_trg.decode(model_out_ids)

            # Print to the console
            print_msg('-' * console_width)
            print_msg(f'Source: {source_text}')
            print_msg(f'Target: {target_text}')
            print_msg(f'Predicted: {model_out_text}')

            count += 1
            if count >= num_examples:
                break


def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        # Build tokenizer
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=['[UNK]','[PAD]', '[SOS]', '[EOS]'], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        # Load existing tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    ds_raw = load_dataset('opus_books', f'{config["lang_src"]}-{config["lang_trg"]}', split='train')

    # Build tokenizers
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_trg = get_or_build_tokenizer(config, ds_raw, config['lang_trg'])

    # Keep 90% for training, 10% for validation
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_trg, config['lang_src'], config['lang_trg'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_trg, config['lang_src'], config['lang_trg'], config['seq_len'])

    max_len_src = 0
    max_len_trg = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        trg_ids = tokenizer_trg.encode(item['translation'][config['lang_trg']]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_trg = max(max_len_trg, len(trg_ids))

    print(f'Max length of source sentences: {max_len_src}')
    print(f'Max length of target sentences: {max_len_trg}')

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_trg

def get_model(config, src_vocab_size, trg_vocab_size):  
    model = Transformer(
        src_vocab_size,
        trg_vocab_size,
        src_pad_idx=0,
        trg_pad_idx=0,
        d_model=config['d_model'],
        N=config['N'],
        heads=config['heads'],
        d_ff=config['d_ff'],
        dropout=config['dropout'],
        max_seq_len=config['seq_len'],
        device=config['device'],
    )
    return model

def train_model(config):
    device = config['device']
    print(f'Using device: {device}')

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_trg = get_ds(config)
    model = get_model(config, len(tokenizer_src.get_vocab()), len(tokenizer_trg.get_vocab())).to(device)

    # Tensorboard
    writer = SummaryWriter(config['experiment_name'])

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    init_epoch = 0
    global_step = 0
    if config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
        print(f'Preloading model weights from {model_filename}')
        state = torch.load(model_filename)
        init_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']

    # Loss function
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer_trg.token_to_id('[PAD]'), label_smoothing=0.1).to(device)

    for epoch in range(init_epoch, config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f'Processing epoch {epoch:02d}')
        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device)  # (B, T)
            decoder_input = batch['decoder_input'].to(device)  # (B, T)
            encoder_mask = batch['encoder_mask'].to(device)  # (B, 1, 1, T)
            decoder_mask = batch['decoder_mask'].to(device)  # (B, 1, T, T)

            # Run the tensors through the transformer
            output = model(encoder_input, decoder_input, encoder_mask, decoder_mask)  # (B, T, trg_vocab_size)

            label = batch['label'].to(device)  # (B, T)

            # output: (B, T, trg_vocab_size) -> (B*T, trg_vocab_size)
            # label:  (B, T) -> (B*T)
            loss = loss_fn(output.view(-1, len(tokenizer_trg.get_vocab())), label.view(-1))
            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})

            # Log the loss
            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            # Backpropagate the loss
            loss.backward()

            # Update the weights
            optimizer.step()
            optimizer.zero_grad()

            global_step += 1

        # Run validation at the end of each epoch
        run_validation(
            model, 
            val_dataloader, 
            tokenizer_src, 
            tokenizer_trg, 
            config['seq_len'], 
            device, 
            lambda msg: batch_iterator.write(msg), 
            global_step, 
            writer, 
            num_examples=2
        )

        # Save the model at the end of the epoch
        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step,
        }, model_filename)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)
    