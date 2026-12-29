# Formula and specification sources

- [Fluke PT100 Resistance Table Generator](https://www.fluke.com/en/learn/tools-calculators/pt100-table-generator): PT385 and PT392 curve coefficients, treated as exact decimals for the supported model families.
- [Fluke 712B RTD Calibrator Users Manual](https://media.fluke.com/b48e6a74-19c1-4faf-addf-b10800c24414_original%20file.pdf), printed page 28: four-wire one-year 0–400 Ω reading accuracy and 0.01 Ω resolution, subject to the manual's operating conditions.

The temperature bound, permitted model parameter ranges and single-fault budget are explicit assumptions of the software contract. Actual sensor deviations must be accounted for in that contract. The field evaluation uses the two public tables below.

- [BIPM CCT Guide on Secondary Thermometry, Industrial Platinum Resistance Thermometers](https://iris.inrim.it/retrieve/handle/11696/73196/dd2573c2-fe2f-e71c-e053-d805fe0ad5dc/BIPM_CCT_Guide_to_IPRTs.pdf), Table 5.3.1, p. 53. Only temperature and resistance columns, including four water triple point readings. Other rows are comparison averages. These are published results, not raw repeated samples.
- [NIST StRD Pontius](https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Pontius.dat), observed load cell calibration. Both blocks appear in file order. Independent variable divided by 150000, response represented in units of 0.00001 in fielddata.py and converted back exactly. The two blocks have the same load settings. Neither the acquisition dates nor independence of the blocks are assumed.
