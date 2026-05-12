#!/usr/bin/env python3
"""
Evaluate a generated PDB against a reference: RMSD, sequence identity, and optional binding energy.

Usage:
    python evaluate_pdb.py <gen_pdb> <ref_pdb> [options]
"""

import argparse
import json
import os
import sys
import numpy as np
from Bio.PDB import PDBParser, Selection

from diffab.utils.biopython_compat import three_to_one
from Bio import pairwise2
from Bio.Align import substitution_matrices


def reslist_rmsd(res_list1, res_list2):
    """Minimum RMSD between two residue lists (dynamic programming alignment on CA)."""
    res_short, res_long = (res_list1, res_list2) if len(res_list1) < len(res_list2) else (res_list2, res_list1)
    M, N = len(res_short), len(res_long)

    def d(i, j):
        coord_i = np.array(res_short[i]['CA'].get_coord())
        coord_j = np.array(res_long[j]['CA'].get_coord())
        return ((coord_i - coord_j) ** 2).sum()

    SD = np.full([M, N], np.inf)
    for i in range(M):
        j = N - (M - i)
        SD[i, j] = sum([ d(i+k, j+k) for k in range(N-j) ])
    
    for j in range(N):
        SD[M-1, j] = d(M-1, j)

    for i in range(M-2, -1, -1):
        for j in range((N-(M-i))-1, -1, -1):
            SD[i, j] = min(
                d(i, j) + SD[i+1, j+1],
                SD[i, j+1]
            )

    min_SD = SD[0, :N-M+1].min()
    best_RMSD = np.sqrt(min_SD / M)
    return best_RMSD


def entity_to_seq(entity):
    """Map a Biopython entity to a one-letter sequence and residue id list."""
    seq = ''
    mapping = []
    for res in Selection.unfold_entities(entity, 'R'):
        try:
            seq += three_to_one(res.get_resname())
            mapping.append(res.get_id())
        except KeyError:
            pass
    assert len(seq) == len(mapping)
    return seq, mapping


def align_sequences(sequence_A, sequence_B, **kwargs):
    """Global alignment with BLOSUM62 and Needleman-Wunsch; returns percent identity."""
    def _calculate_identity(sequenceA, sequenceB):
        sa, sb, sl = sequenceA, sequenceB, len(sequenceA)
        matches = [sa[i] == sb[i] for i in range(sl)]
        seq_id = (100 * sum(matches)) / sl
        return seq_id

    matrix = kwargs.get('matrix', substitution_matrices.load("BLOSUM62"))
    gap_open = kwargs.get('gap_open', -10.0)
    gap_extend = kwargs.get('gap_extend', -0.5)

    alns = pairwise2.align.globalds(sequence_A, sequence_B,
                                    matrix, gap_open, gap_extend,
                                    penalize_end_gaps=(False, False) )

    best_aln = alns[0]
    aligned_A, aligned_B, score, begin, end = best_aln

    seq_id = _calculate_identity(aligned_A, aligned_B)
    return (aligned_A, aligned_B), seq_id


def reslist_seqid(res_list1, res_list2):
    """Sequence identity (%) between two residue lists after alignment."""
    seq1, _ = entity_to_seq(res_list1)
    seq2, _ = entity_to_seq(res_list2)
    _, seq_id = align_sequences(seq1, seq2)
    return seq_id


def extract_reslist(model, chain_id, residue_first=None, residue_last=None):
    """Extract residues for ``chain_id``, optionally restricted to [residue_first, residue_last]."""
    chain = model[chain_id]
    reslist = []
    
    if residue_first is not None and residue_last is not None:
        if not isinstance(residue_first, tuple):
            residue_first = (chain_id, residue_first)
        if not isinstance(residue_last, tuple):
            residue_last = (chain_id, residue_last)
        
        assert residue_first[0] == residue_last[0] == chain_id
        
        residue_first, residue_last = tuple(residue_first), tuple(residue_last)
        pos_first, pos_last = residue_first[1:], residue_last[1:]
        
        for res in Selection.unfold_entities(chain, 'R'):
            pos_current = (res.id[1], res.id[2] if len(res.id) >= 3 else ' ')
            if pos_first <= pos_current <= pos_last:
                reslist.append(res)
    else:
        for res in Selection.unfold_entities(chain, 'R'):
            reslist.append(res)
    
    return reslist


def get_all_residues(model):
    """All residues per chain in the model."""
    all_residues = {}
    for chain in model:
        reslist = []
        for res in Selection.unfold_entities(chain, 'R'):
            reslist.append(res)
        if len(reslist) > 0:
            all_residues[chain.id] = reslist
    return all_residues


def calculate_rmsd_and_seqid(gen_pdb, ref_pdb, chain_id=None, residue_first=None, residue_last=None):
    """RMSD and sequence identity for selected scope."""
    parser = PDBParser(QUIET=True)
    model_gen = parser.get_structure("gen", gen_pdb)[0]
    model_ref = parser.get_structure("ref", ref_pdb)[0]

    if chain_id:
        reslist_gen = extract_reslist(model_gen, chain_id, residue_first, residue_last)
        reslist_ref = extract_reslist(model_ref, chain_id, residue_first, residue_last)
    else:
        all_res_gen = get_all_residues(model_gen)
        all_res_ref = get_all_residues(model_ref)
        
        reslist_gen = []
        reslist_ref = []
        for chain_id_key in sorted(set(list(all_res_gen.keys()) + list(all_res_ref.keys()))):
            if chain_id_key in all_res_gen and chain_id_key in all_res_ref:
                reslist_gen.extend(all_res_gen[chain_id_key])
                reslist_ref.extend(all_res_ref[chain_id_key])

    if len(reslist_gen) == 0 or len(reslist_ref) == 0:
        raise ValueError("No residues extracted; check PDB paths and chain IDs.")

    rmsd = reslist_rmsd(reslist_gen, reslist_ref)
    seqid = reslist_seqid(reslist_gen, reslist_ref)
    
    return rmsd, seqid


def calculate_interface_energy(pdb_path, ab_chains, ag_chains):
    """Interface dG using PyRosetta InterfaceAnalyzerMover."""
    try:
        import pyrosetta
        from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
    except ImportError:
        raise ImportError(
            "PyRosetta is required for binding energy. Install PyRosetta or pass --no-energy."
        )
    
    try:
        pyrosetta.init(' '.join([
            '-mute', 'all',
            '-use_input_sc',
            '-ignore_unrecognized_res',
            '-ignore_zero_occupancy', 'false',
            '-load_PDB_components', 'false',
            '-relax:default_repeats', '2',
            '-no_fconfig',
        ]))
    except Exception:
        pass  # already initialized
    
    pose = pyrosetta.pose_from_pdb(pdb_path)
    interface = f"{''.join(ab_chains)}_{''.join(ag_chains)}"
    mover = InterfaceAnalyzerMover(interface)
    mover.set_pack_separated(True)
    mover.apply(pose)
    return pose.scores['dG_separated']


def main():
    parser = argparse.ArgumentParser(
        description='Compare generated vs reference PDB: RMSD, sequence identity, optional binding energy.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate_pdb.py gen.pdb ref.pdb

  python evaluate_pdb.py gen.pdb ref.pdb --chain H

  python evaluate_pdb.py gen.pdb ref.pdb --chain H --residue-first "(H,100)" --residue-last "(H,110)"

  python evaluate_pdb.py gen.pdb ref.pdb --ab-chains H L --ag-chains A

  python evaluate_pdb.py gen.pdb ref.pdb --no-energy
        """
    )
    
    parser.add_argument('gen_pdb', type=str, help='Path to generated PDB')
    parser.add_argument('ref_pdb', type=str, help='Path to reference PDB')
    parser.add_argument('--chain', type=str, default=None,
                        help='Chain ID to score (e.g. H, L). If omitted, all chains are merged.')
    parser.add_argument('--residue-first', type=str, default=None, 
                       help='First residue as (chain,resnum) or (chain,resnum,icode), e.g. (H,100) or (H,100,A)')
    parser.add_argument('--residue-last', type=str, default=None,
                       help='Last residue, same tuple format, e.g. (H,110)')
    parser.add_argument('--ab-chains', type=str, nargs='+', default=None,
                       help='Antibody chain IDs for interface energy, e.g. --ab-chains H L')
    parser.add_argument('--ag-chains', type=str, nargs='+', default=None,
                       help='Antigen chain IDs for interface energy, e.g. --ag-chains A')
    parser.add_argument('--no-energy', action='store_true', default=False,
                       help='Skip binding energy')
    parser.add_argument('--cdr', type=str, default=None,
                       choices=['cdr_h1','cdr_h2','cdr_h3','cdr_l1','cdr_l2','cdr_l3'],
                       help='Score a named CDR region (requires --cdr-map)')
    parser.add_argument('--cdr-map', type=str, default=None,
                       help='JSON path defining CDR spans, e.g. {"cdr_h3": {"first": ["H",95," "], "last": ["H",102," "]}}')
    
    args = parser.parse_args()
    
    residue_first = None
    residue_last = None
    chain_id = args.chain if args.chain else None

    if args.cdr is not None:
        if not args.cdr_map:
            print('Error: --cdr requires --cdr-map with CDR span JSON.', file=sys.stderr)
            sys.exit(2)
        if not os.path.exists(args.cdr_map):
            print(f'Error: CDR map file not found: {args.cdr_map}', file=sys.stderr)
            sys.exit(2)
        try:
            with open(args.cdr_map, 'r') as f:
                cdr_map = json.load(f)
        except Exception as e:
            print(f'Error: failed to read CDR map: {e}', file=sys.stderr)
            sys.exit(2)

        key = args.cdr.lower()
        if key not in cdr_map:
            print(f'Error: key {key} not found in CDR map.', file=sys.stderr)
            sys.exit(2)
        entry = cdr_map[key]
        try:
            residue_first = tuple(entry['first'])
            residue_last = tuple(entry['last'])
            chain_id = residue_first[0]
        except Exception:
            print('Error: CDR map entries must be {"first": [chain,resnum,icode], "last": [...]}', file=sys.stderr)
            sys.exit(2)
    else:
        if args.residue_first:
            residue_first = eval(args.residue_first)
        if args.residue_last:
            residue_last = eval(args.residue_last)
    
    print("=" * 60)
    print("PDB evaluation")
    print("=" * 60)
    print(f"Generated: {args.gen_pdb}")
    print(f"Reference: {args.ref_pdb}")
    if chain_id:
        print(f"Chain: {chain_id}")
        if residue_first and residue_last:
            print(f"Residue span: {residue_first} - {residue_last}")
    else:
        print("Scope: all chains")
    print("-" * 60)
    
    try:
        print("Computing RMSD and sequence identity...")
        chain_id = args.chain if args.chain else None
        rmsd, seqid = calculate_rmsd_and_seqid(
            args.gen_pdb, 
            args.ref_pdb, 
            chain_id=chain_id,
            residue_first=residue_first,
            residue_last=residue_last
        )
        print(f"RMSD (Å): {rmsd:.4f}")
        print(f"Sequence identity (%): {seqid:.2f}")
        
        if not args.no_energy:
            if args.ab_chains and args.ag_chains:
                print("\nComputing binding energy...")
                try:
                    dG_gen = calculate_interface_energy(args.gen_pdb, args.ab_chains, args.ag_chains)
                    dG_ref = calculate_interface_energy(args.ref_pdb, args.ab_chains, args.ag_chains)
                    ddG = dG_gen - dG_ref
                    
                    print(f"dG (generated, kcal/mol): {dG_gen:.4f}")
                    print(f"dG (reference, kcal/mol): {dG_ref:.4f}")
                    print(f"ddG (kcal/mol): {ddG:.4f}")
                except Exception as e:
                    print(f"Binding energy failed: {e}")
                    print("Install PyRosetta or use --no-energy.")
            else:
                print("\nSkipping binding energy (no --ab-chains / --ag-chains).")
                print("Pass --ab-chains and --ag-chains to compute interface energy.")
        else:
            print("\nSkipping binding energy (--no-energy).")
        
        print("=" * 60)
        print("Done.")
        
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
