# Newer Biopython may not export three_to_one from Bio.PDB.Polypeptide.
try:
    from Bio.PDB.Polypeptide import three_to_one
except ImportError:
    try:
        from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
    except ImportError:
        from Bio.SeqUtils import seq1

        def three_to_one(three):
            return seq1(three)
    else:

        def three_to_one(three):
            t = three.strip().upper()
            if t in protein_letters_3to1:
                return protein_letters_3to1[t]
            if t in protein_letters_3to1_extended:
                return protein_letters_3to1_extended[t]
            raise KeyError(three)
