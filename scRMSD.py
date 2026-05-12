import os
import glob
import numpy as np
import Bio.PDB
from Bio.PDB import PDBParser, Superimposer
from io import StringIO
import pandas as pd
import argparse

import torch
from transformers import AutoTokenizer, EsmForProteinFolding

# ================= 1. Definitions =================
CHOTHIA_CDR = {
    "H_CDR1": (26, 32), "H_CDR2": (52, 56), "H_CDR3": (95, 102),
    "L_CDR1": (24, 34), "L_CDR2": (50, 56), "L_CDR3": (89, 97)
}
AA_MAP = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D', 'CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

# ================= 2. Utilities =================
def get_chain_data_bb(chain):
    """Extract sequence, backbone atoms (N, CA, C, O), and residue objects."""
    seq, bb_atoms, res_objs = [], [], []
    for res in chain:
        if res.id[0] == ' ' and res.get_resname() in AA_MAP:
            # Require all four backbone atoms
            if all(atom in res for atom in ['N', 'CA', 'C', 'O']):
                seq.append(AA_MAP[res.get_resname()])
                # Store four atoms per residue for indexed access later
                bb_atoms.append([res['N'], res['CA'], res['C'], res['O']])
                res_objs.append(res)
    return "".join(seq), bb_atoms, res_objs

def query_esmfold_local(sequence, model, tokenizer, device="cuda"):
    try:
        if not sequence or len(sequence) < 1:
            print(" -> [WARN] Empty sequence")
            return None

        inputs = tokenizer([sequence], return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)

        pdbs = model.output_to_pdb(outputs)

        if not pdbs or len(pdbs) == 0:
            print(" -> [ERROR] ESMFold returned no structure")
            return None

        return pdbs[0]

    except Exception as e:
        print(f"[ERROR] Local prediction failed: {e}")
        print("[ERROR] Sequence that failed:", sequence)
        return None

# ================= 3. Batch evaluation =================
def run_batch_eval(mode_dir, use_rosetta=False):
    # Load local ESMFold model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n>>> Loading ESMFold on {device.type.upper()}...")
    
    tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained(
        "facebook/esmfold_v1", 
        torch_dtype=torch.float32, 
        use_safetensors=True
    )
    model = model.eval().to(device)
    model.trunk.set_chunk_size(64) 
    print(">>> Model loaded.\n")

    results_list = []
    parser = PDBParser(QUIET=True)
    
    pattern = os.path.join(mode_dir, "*", "*", "*.pdb")
    all_files = glob.glob(pattern)
    
    if use_rosetta:
        pdb_files = sorted(list(set([f for f in all_files if f.endswith("_rosetta.pdb")])))
    else:
        pdb_files = sorted(list(set([f for f in all_files if f.endswith(".pdb") and "_rosetta" not in f])))

    total_count = len(pdb_files)
    if total_count == 0:
        print(f"[!] Error: No PDB files found under {mode_dir}.")
        return

    print(f">>> Starting evaluation | mode: {os.path.basename(mode_dir)} | count: {total_count}")
    print("-" * 60)

    try:
        for idx, pdb_path in enumerate(pdb_files, 1):
            try:
                path_parts = pdb_path.split(os.sep)
                file_name = path_parts[-1]
                cdr_type = path_parts[-2]      
                sample_folder = path_parts[-3] 
                
                folder_info = sample_folder.split('_')
                raw_id = folder_info[0]
                formatted_id = str(raw_id).zfill(4) 
                pdb_code = folder_info[1] 
                heavy_chain_id = folder_info[2]
                light_chain_id = folder_info[3]
                antigen_chain_id = folder_info[4]
                
                if "H_CDR" in cdr_type:
                    target_chain_id = folder_info[2]
                elif "L_CDR" in cdr_type:
                    target_chain_id = folder_info[3]
                else: continue

                # Parse ground-truth PDB
                struct_gen = parser.get_structure("gen", pdb_path)
                if target_chain_id not in struct_gen[0]: continue
                
                chain_gen = struct_gen[0][target_chain_id]
                sequence, bb_gen, res_gen = get_chain_data_bb(chain_gen)
                
                # Local ESMFold prediction
                pred_pdb = query_esmfold_local(sequence, model, tokenizer, device)
                if not pred_pdb:
                    print(f"[{idx}/{total_count}] FAIL | ID: {formatted_id} | local prediction failed")
                    continue
                
                # Parse predicted PDB
                struct_pred = parser.get_structure("pred", StringIO(pred_pdb))
                pred_chain = struct_pred[0]['A']
                _, bb_pred, _ = get_chain_data_bb(pred_chain)

                min_l = min(len(bb_gen), len(bb_pred))

                # Split residue indices into framework vs CDR
                fwr_indices = []
                cdr_indices = []
                cdr_range = CHOTHIA_CDR.get(cdr_type, (0, 0))

                for i in range(min_l):
                    res_num = res_gen[i].id[1]
                    if cdr_range[0] <= res_num <= cdr_range[1]:
                        cdr_indices.append(i)
                    else:
                        fwr_indices.append(i)

                if len(fwr_indices) == 0 or len(cdr_indices) == 0:
                    print(f"[{idx}/{total_count}] WARN: {formatted_id} missing FWR or CDR span, skip.")
                    continue

                # Collect framework backbone atoms for superposition
                fwr_atoms_gen = []
                fwr_atoms_pred = []
                for i in fwr_indices:
                    fwr_atoms_gen.extend(bb_gen[i])
                    fwr_atoms_pred.extend(bb_pred[i])

                imposer = Superimposer()
                imposer.set_atoms(fwr_atoms_gen, fwr_atoms_pred)
                # Apply rotation/translation to the full predicted structure
                imposer.apply(struct_pred.get_atoms())

                # CDR backbone RMSD after alignment (scRMSD)
                cdr_coords_gen = []
                cdr_coords_pred = []
                for i in cdr_indices:
                    for atom in bb_gen[i]:
                        cdr_coords_gen.append(atom.coord)
                    for atom in bb_pred[i]:
                        cdr_coords_pred.append(atom.coord)

                if cdr_coords_gen:
                    coords_gen_np = np.array(cdr_coords_gen)
                    coords_pred_np = np.array(cdr_coords_pred)
                    diffs = coords_gen_np - coords_pred_np
                    # RMS over per-atom squared distances
                    scrmsd = np.sqrt(np.mean(np.sum(diffs**2, axis=1)))
                    
                    results_list.append({
                        "ID": formatted_id,
                        "PDB_Code": pdb_code,
                        "Heavy_Chain": heavy_chain_id,
                        "Light_Chain": light_chain_id,
                        "Antigen_Chain": antigen_chain_id,
                        "CDR": cdr_type,
                        "scRMSD": round(scrmsd, 4),
                        "File": file_name,
                        "target_chain_id": target_chain_id
                    })
                    print(f"[{idx}/{total_count}] OK | ID: {formatted_id}_{pdb_code}_{heavy_chain_id}_{light_chain_id}_{antigen_chain_id} | region: {cdr_type} | scRMSD: {scrmsd:.4f} Å")
                
            except Exception as e:
                print(f"[{idx}/{total_count}] Exception while processing file: {e}")
                continue

    except KeyboardInterrupt:
        print("\n[!] Interrupted by user. Aggregating partial results...")
    
    finally:
        if results_list:
            df = pd.DataFrame(results_list)
            suffix = "rosetta" if use_rosetta else "raw"
            out_path = os.path.join(mode_dir, f"scrmsd_{suffix}_bb_results.csv")  # suffix marks backbone-based metric
            df.to_csv(out_path, index=False)

            print("\n" + "="*60)
            print(f"Done. Summary (backbone RMSD - {suffix}):")
            print(f"{'CDR':<10} | {'Count':<6} | {'Mean':<12} | {'Std':<12}")
            print("-" * 60)
            
            stats = df.groupby("CDR")["scRMSD"].agg(['count', 'mean', 'std']).reset_index()
            for _, row in stats.iterrows():
                std_val = row['std'] if not pd.isna(row['std']) else 0.0
                print(f"{row['CDR']:<10} | {int(row['count']):<8} | {row['mean']:<12.4f} | {std_val:<12.4f}")
            print("="*60)
            print(f">>> Details saved to: {out_path}\n")
        else:
            print("\n>>> No valid evaluation rows were produced.")

# ================= 4. CLI =================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="e.g. ./results/dit_codesign_single")
    parser.add_argument("--rosetta", action="store_true")
    args = parser.parse_args()
    
    run_batch_eval(os.path.abspath(args.path), use_rosetta=args.rosetta)
