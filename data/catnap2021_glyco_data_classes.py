"""Epitope-class membership for catnap2021_glyco_data.parquet.

Drop-in replacement for the two dicts hardcoded in
bNAbs_zero_shot.py, regenerated for this antibody set:

    from catnap2021_glyco_data_classes import (
        grouped_bnAbs_of_interest, grouped_accessory_abs)

Classes come from bNAbs_zero_shot.py where it already knows
the antibody, and from catnap_antibody-types_w_class_O.csv
otherwise. Antibodies with no class are not in the parquet.
"""

grouped_bnAbs_of_interest = {
    'C3_V3': ['2G12', 'PGT128', 'PGT121', '10-1074', 'PGT135', 'DH270.1', 'DH270.5', 'DH270.6', 'VRC29.03'],
    'CD4bs': ['3BNC117', 'b12', 'VRC01', 'VRC07', 'HJ16', 'NIH45-46', 'VRC-CH31', 'VRC-PG04', 'VRC03', 'VRC13'],
    'MPER': ['2F5', '4E10'],
    'gp120_gp41': ['8ANC195', '35O22', 'PGT151', 'VRC34.01'],
    'V1_V2': ['PG9', 'PG16', 'CH01', 'PGT145', 'VRC26.25', 'PGDM1400', 'VRC38.01', 'VRC26.08'],
}

grouped_accessory_abs = {
    'C3_V3': ['10-1074-IgG3C', '10-1074GM', '10-1074V', '10-1121', '10-1130', '10-1146', '10-1341', '10-1369', '10-259', '10-303', '10-410', '10-847', '10-996', '10A3', '10A37', '1F10', '2191', '2219', '2557', '2558', '3019', '3074', '3694', '3791', '3869', '3881', '3904', '3906', '4022', '4025', '4121', '4139', '4210', '447-52D', '4487', '4490', '4508', '48d', 'AIIMS-P01', 'BF520.1', 'BG18', 'BG8', 'Bi-NAb', 'Bi-ScFv', 'BiIA-DG', 'BiIA-SG', 'CH14', 'CH48', 'DH270.2', 'DH270.3', 'DH270.4', 'DH270.IA1', 'DH270.IA2', 'DH270.IA3', 'DH270.IA4', 'DH563', 'HGN194', 'KD-247', 'PCDN-33A', 'PCDN-38A', 'PCDN-38B', 'PGDM11', 'PGDM12', 'PGDM21', 'PGT121GM', 'PGT122', 'PGT123', 'PGT124', 'PGT125', 'PGT126', 'PGT127', 'PGT128-IgG3C', 'PGT130', 'PGT131', 'PGT135-IgG3C', 'PGT136', 'PGT137', 'QA013.2', 'VRC21.01', 'VRC21.02', 'VRC22.01', 'VRC24', 'VRC28.01', 'VRC29.01', 'VRC29.02', 'VRC29.04', 'VRC41.01', 'VRC41.02'],
    'CD4bs': ['12A12', '12A21', '15e', '179NC75', '17b', '1B2530', '1B5', '1C2', '1F7', '1NC9', '2909', '2D4', '3BNC117-IgG3C', '3BNC55', '3BNC60', '3BNC62', '3E3', '45-46m2', '45-46m25', '45-46m28', '45-46m7', '561_01_18', '561_01_55', '561_02_12', '8ANC131', '8ANC134', 'A12', 'A14', 'A16', 'B21', 'B9', 'C8', 'CAP257-RH1', 'CD4-Ig', 'CH103', 'CH104', 'CH105', 'CH106', 'CH13', 'CH16', 'CH17', 'CH18', 'CH235', 'CH235.12', 'CH235.9', 'CH27', 'CH28', 'CH44', 'CH45', 'CH98', 'D7', 'DRVIA7', 'F105', 'IOMA', 'J3', 'JM2', 'JM3', 'JM4', 'JM4-IgG2b', 'JM4-IgG3', 'JM5', 'N6', 'NC37', 'NIH45-46G54F', 'NIH45-46G54W', 'NIH45-46G54Y', 'NIH45-46WPY', 'NIH45-46WY', 'PG16-iMab', 'PG9-iMab', 'Tri-NAb', 'VRC-CH30', 'VRC-CH32', 'VRC-CH33', 'VRC-CH34', 'VRC-PG04b', 'VRC-PG19', 'VRC-PG20', 'VRC02', 'VRC06', 'VRC06b', 'VRC07-501-LS', 'VRC07-508-LS', 'VRC07-523-LS', 'VRC07-544-LS', 'VRC07xPG9-16', 'VRC16', 'VRC18', 'VRC23', 'VRC23b', 'VRC27', 'Y498', 'b13', 'gVRC-H1dC38-VRC01L', 'iMab', 'sCD4'],
    'MPER': ['10E8', '10E8 IgG mutant 1', '10E8 IgG mutant 2', '10E8 IgG mutant 3', '10E8 IgG mutant 5', '10E8v4', '10E8v4-5R-100cF', '7H6', 'CH12', 'DH511.1', 'DH511.11P', 'DH511.12P', 'DH511.2', 'DH511.2_K3', 'DH511.3', 'DH511.4', 'DH511.5', 'DH511.6', 'DH517', 'Z13e1', 'm66', 'm66-G30K', 'm66-S28H', 'm66-S28H-G30K', 'm66-S28H-G30K-S31K', 'm66-S31K', 'm66-Y100eW', 'm66.6'],
    'gp120_gp41': ['10J4', '10M6', '13I10', '1E1', '1E2', '1H9', '2E7', '2N5', '3BC176', '3BC315', '4O20', '7B9', '7K3', '8ANC195-IgG3C', 'ACS202', 'HK20', 'PGC14', 'PGT151-IgG3C', 'PGT152', 'PGT153', 'PGT154', 'PGT155', 'PGT156', 'PGT157', 'PGT158', 'VRC-PG05', 'VRC34YD.01', 'VRC34YD.02', 'VRC34YD.03', 'VRC34YD.04', 'VRC34YD.05', 'VRC34YD.06', 'VRC34YD.07', 'vFP1.01', 'vFP16.02', 'vFP20.01', 'vFP5.01', 'vFP7.04', 'vFP7.05'],
    'V1_V2': ['1357', '1361', '1393A', '2158', '697-D', '830A', 'BG1', 'CH02', 'CH03', 'CH04', 'PCT64-18B', 'PCT64-18C', 'PCT64-18D', 'PCT64-18F', 'PCT64-24A', 'PCT64-24B', 'PCT64-24E', 'PCT64-24F', 'PCT64-24G', 'PCT64-24H', 'PCT64-35B', 'PCT64-35C', 'PCT64-35D', 'PCT64-35E', 'PCT64-35F', 'PCT64-35G', 'PCT64-35H', 'PCT64-35I', 'PCT64-35K', 'PCT64-35M', 'PCT64-35N', 'PCT64-35O', 'PCT64-35S', 'PG9-PG16-RSH', 'PGDM1401', 'PGDM1402', 'PGDM1403', 'PGDM1404', 'PGDM1405', 'PGDM1406', 'PGT141', 'PGT142', 'PGT143', 'PGT144', 'QA013.19', 'QA013.3', 'QA013.32', 'QA013.4', 'QA013.53', 'VRC26.01', 'VRC26.02', 'VRC26.03', 'VRC26.04', 'VRC26.05', 'VRC26.06', 'VRC26.07', 'VRC26.09', 'VRC26.10', 'VRC26.11', 'VRC26.12', 'VRC26.13', 'VRC26.14', 'VRC26.15', 'VRC26.16', 'VRC26.17', 'VRC26.18', 'VRC26.19', 'VRC26.20', 'VRC26.21', 'VRC26.22', 'VRC26.23', 'VRC26.24', 'VRC26.26', 'VRC26.27', 'VRC26.28', 'VRC26.29', 'VRC26.30', 'VRC26.31', 'VRC26.32', 'VRC26.33', 'VRC38.02', 'VRC38.03', 'VRC38.04', 'VRC38.05', 'VRC38.06', 'VRC38.07', 'VRC38.08', 'VRC38.09', 'VRC38.10', 'VRC38.11', 'VRC38.12', 'VRC38.13', 'VRC38.14'],
}
