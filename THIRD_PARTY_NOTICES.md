# Third-Party Data Sources and Attribution Notices

This repository contains original code and synthetic simulation outputs alongside derived tables referencing external public datasets. Native head meshes, raw clinical EEG recordings, and third-party source code are not redistributed here.

1. **SimNIBS Ernie Extended v1.0 Head Model (Derived Electric-Field Vectors)**
   - Citation: Van Hoornweder, S., Cappozzo, V., De Herde, L., Puonti, O., Siebner, H. R., Meesen, R. L. J., & Thielscher, A. (2024). Head and shoulders—The impact of an extended head model on the simulation and optimization of transcranial electric stimulation. *Imaging Neuroscience*, 2, imag-2-00379. https://doi.org/10.1162/imag_a_00379
   - Terms: Creative Commons Attribution–NonCommercial 4.0 International (CC BY-NC 4.0). The 76-node electrical input vectors in data/D1_model_and_cohorts/regional_inputs.json were sampled from simulated fields on this template and normalized for the model. These derived values retain CC BY-NC 4.0 terms (https://creativecommons.org/licenses/by-nc/4.0/). The native head meshes and full finite-element fields are excluded.

2. **SimNIBS Software**
   - Citation: Saturnino, G. B., Puonti, O., Nielsen, J. D., Antonenko, D., Madsen, K. H., & Thielscher, A. (2019). SimNIBS 2.1: A comprehensive pipeline for individualized electric field modelling for transcranial brain stimulation. https://doi.org/10.1007/978-3-030-21293-3_1

3. **The Virtual Brain (TVB)**
   - Citation: Sanz Leon, P., Knock, S. A., Woodman, M. M., Domide, L., Mersmann, J., McIntosh, A. R., & Jirsa, V. (2013). The Virtual Brain: A simulator of primate brain network dynamics. *Frontiers in Neuroinformatics*, 7, Article 10. https://doi.org/10.3389/fninf.2013.00010

4. **Multicenter Resting-EEG Marker & Neuropsychological Release**
   - Data DOI: https://doi.org/10.5281/zenodo.20206227 (CC BY 4.0)
   - Source code DOI: https://doi.org/10.5281/zenodo.20208432

5. **Additional Exploratory Clinical/Healthy Comparison Cohorts**
   - Greek AD cohort: OpenNeuro `ds004504`, version 1.0.9 (https://doi.org/10.18112/openneuro.ds004504.v1.0.9)
   - Czech AD/MCI cohort: Figshare, version 1 (https://doi.org/10.6084/m9.figshare.5450293.v1)
   - Healthy Leipzig cohort (LEMON): Babayan et al. (2019), *Scientific Data*, 6(1), 180308 (https://doi.org/10.1038/sdata.2018.308)
