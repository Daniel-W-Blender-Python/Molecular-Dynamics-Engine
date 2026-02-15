# Molecular-Dynamics-Engine
This repository explores the basics of molecular dynamics simulations, providing the mathematical building blocks as well as concrete examples in python using OpenMM and a custom engine.

The custom molecular dynamics engine in this repository is primarily intended for basic molecular interactions as well as basic cellular simulations. There is a section in the code that contains a dictionary of atoms, molecules, and their respective properties such as Lennard-Jones potential values of epsilon and sigma as well as atom radius, mass, etc.

Additionally, I've added an implicit solvent (in this case, using the Born dilectric approximation) to model aqueous solutions much faster.

As for the mathematical and physical foundations for molecular dynamics, I created a mini course in Google Colab which contains the mathematical derivations as well as example usages with OpenMM.

For the wholistic derivation of simulation fundamentals, start with the OpenMM diatomic nitrogen lesson: https://colab.research.google.com/drive/1aXJsxQ1wxRycfJQeSVZTxzVPXa64NABU?usp=sharing
Next, I explain how we model dipole-dipole interactions, ion-dipole interactions, and the rotation of water molecules: https://colab.research.google.com/drive/1ftJLrv7oOOtp-jt64qpFIg_kL2lRCKgc?usp=sharing
Finally, I put these mathematical steps into an easy-to-use molecular dynamics engine (this notebook also has an explanation of the Born dilectric): https://colab.research.google.com/drive/1yqmjD0Hqa3lrlsX3Zua7iq3NCoNrHzU2?usp=sharing
