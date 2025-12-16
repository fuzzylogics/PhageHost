# use any bioinfo tool to extract ORFs from your phage genome(s)
# for example phanotate: https://github.com/deprekate/PHANOTATE
# phanotate.py -f <phage_genome>.fasta -o <output_orfs.fasta> -f faa

# use the following format for the fasta (faa) file of all ORFs
# ...
# ><phage_id>_<gene_id>
# <seq>
# >...
# for example:
# ...
# >RCIP0259_scaf1.137095
# MNSSKVFNSQARAVGGFAHAIKNDQI...
# >...

import argparse
import numpy as np
import pandas as pd
import torch
import yaml
from ml_collections import ConfigDict
from copy import deepcopy

# using cpu may lead to slightly different results due to precision differences
# device = torch.device('cpu')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from tailseek.utils import BatchConverter
from tailseek.utils import Alphabet

cfg_path = './configs/cfg_test_classify_new_phage.yml'
cfg = yaml.safe_load(open(cfg_path))
model_cfg = ConfigDict(cfg['protein_classifier']['model'])

alphabet = Alphabet.from_architecture('ESM-1b')
batch_converter = BatchConverter(alphabet, dynamic_length=True, truncation_seq_length=model_cfg.max_encoder_length-2)

def collate_batch(df_seqs: pd.DataFrame, aa_per_batch=10000):
    df_seqs = df_seqs.sort_values(by='seq', key=lambda x: x.str.len())
    all_seq = []
    batch = []
    cumu_n_seq = 0
    for name, seq in df_seqs[['name', 'seq']].values:
        if cumu_n_seq * len(seq) > aa_per_batch:
            all_seq.append(batch)
            batch = []
            cumu_n_seq = 0
        batch.append((name, seq))
        cumu_n_seq += 1
    all_seq.append(batch)
    return all_seq

def get_logit(batch, model):
    with torch.no_grad():
        protein_ids, _, tokenized_seqs = batch_converter(batch)
        tokenized_seqs = tokenized_seqs.to(model.device)
        batch = {'protein':
                 {'tokens': tokenized_seqs,
                  }
                 }
        outputs = model(batch)
        logits = outputs['class_logits'].cpu()
    return logits

def gen_logit_column(data_df: pd.DataFrame, model, name_col='name', seq_col='seq'):
    data_df = deepcopy(data_df[[name_col, seq_col]])
    data_df.columns = ['name', 'seq']
    all_seqs = collate_batch(data_df, aa_per_batch=10000)
    all_logits = []
    for i, batch in enumerate(all_seqs):
        print(f'Processing batch {i+1}/{len(all_seqs)}')
        all_logits.append(get_logit(batch, model))
    name_to_logits = {}
    for i, (seq_batch, logits_batch) in enumerate(zip(all_seqs, all_logits)):
        for (name, seq), logits in zip(seq_batch, logits_batch):
            name_to_logits[name] = logits
    return data_df['name'].map(name_to_logits)

def parse_fasta(fasta_file):
    sequence_labels, sequence_strs = [], []
    cur_seq_label = None
    buf = []
    def _flush_current_seq():
        nonlocal cur_seq_label, buf
        if cur_seq_label is None:
            return
        sequence_labels.append(cur_seq_label)
        sequence_strs.append("".join(buf))
        cur_seq_label = None
        buf = []
    with open(fasta_file, "r") as infile:
        for line_idx, line in enumerate(infile):
            if line.startswith(">"):  # label line
                _flush_current_seq()
                line = line[1:].strip()
                if len(line) > 0:
                    cur_seq_label = line
                else:
                    cur_seq_label = f"seqnum{line_idx:09d}"
            else:  # sequence line
                buf.append(line.strip())
    _flush_current_seq()
    assert len(set(sequence_labels)) == len(
        sequence_labels
    ), "Found duplicate sequence labels"
    return sequence_labels, sequence_strs

# Load TailSeek, the phage tail fiber model
my_model_path = './model_checkpoints/TailSeek.ckpt'
from tailseek.model import ProteinClassifier
my_model = ProteinClassifier.load_from_checkpoint(my_model_path,
                                                  map_location=device,
                                                  model_cfg=model_cfg,
                                                  training_cfg=None, inference_cfg=None,
                                                  **cfg['data']['processing'],
                                                  )


# fasta_file = './example.fasta'
argument_parser = argparse.ArgumentParser()
argument_parser.add_argument('-f', '--fasta_file', 
                             type=str, 
                             default='./data/example.fasta',
                             help='Path to the fasta file containing phage ORF sequences')
args = argument_parser.parse_args()
fasta_file = args.fasta_file

sequence_labels, sequence_strs = parse_fasta(fasta_file)
phage_proteins = pd.DataFrame({'ORFname': sequence_labels, 'seq': sequence_strs})
# phage_proteins['phage_name'] = phage_proteins['ORFname'].map(lambda x: x.split('_')[0])

phage_proteins['logits'] = gen_logit_column(phage_proteins, my_model, name_col='ORFname', seq_col='seq')
phage_proteins['predicted_p_true'] = phage_proteins['logits'].map(lambda x: x.softmax(dim=0)[1].item())
phage_proteins = phage_proteins.sort_values(by=['ORFname', 'predicted_p_true'], ascending=[True, False])
phage_proteins['predicted_as_tail_fiber'] = phage_proteins['predicted_p_true'] >= 0.5

phage_proteins.to_csv('./predictions/tail_fiber_prediction.csv', index=False)