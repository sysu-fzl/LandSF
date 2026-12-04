#include <define.h>

! #ifdef DataAssimilation
MODULE MOD_DA_Ensemble
!-----------------------------------------------------------------------
! DESCRIPTION:
!    Provide functions to generate ensemble samples for data assimilation
!
! REFERENCES:
!    [1] Algorithm Theoretical Basis Document Level 4 Surface and Root
!        Zone Soil Moisture (L4_SM) Data Product
!
! AUTHOR:
!   Lu Li, 12/2024: Initial version
!   Lu Li, 10/2025: Consider correlation & AR(1) process
!-----------------------------------------------------------------------
   USE MOD_Precision
   USE MOD_Namelist
   USE MOD_Vars_TimeVariables
   USE MOD_DA_Vars_TimeVariables
   USE MOD_Vars_1DForcing
   USE MOD_LandPatch
   IMPLICIT NONE
   SAVE

   ! public functions
   PUBLIC :: ensemble
   PUBLIC :: ensemble_state_init
   PUBLIC :: init_soil_perturbation
   PUBLIC :: apply_soil_perturbation

   ! local parameters
   ! forcing [parameters used here is consistent with SMAP L4 (Table 4 in [1])]
   integer,  parameter :: nvar = 4                                   ! number of pertutated forcing variables
   real(r8), parameter :: tau_ar = 24.0                              ! correlation time scale in hours

   real(r8) :: dt                                                    ! time step in hours
   real(r8) :: phi                                                   ! AR(1) autocorrelation coefficient consider time scale
   real(r8) :: sigma_eps                                             ! standard deviation of noise in AR(1) process
   real(r8), dimension(nvar) :: sigma = (/0.5, 0.3, 50.0, 1.0/)      ! standard deviation of perturbed forcing variables (prcp, sw, lw, t)
   real(r8), dimension(nvar, nvar) :: C = reshape([ &
         1.0, -0.8,  0.5, 0.0, &
        -0.8,  1.0, -0.5, 0.4, &
         0.5, -0.5,  1.0, 0.4, &
         0.0,  0.4,  0.4, 1.0], shape=[nvar, nvar])                  ! cross-correlation matrix between perturbed forcing variables
   real(r8), allocatable :: r_prev(:,:,:)                            ! previous perturbation (numpatch, nvar, DEF_DA_ENS_NUM)
   real(r8), allocatable :: r_curr(:,:,:)                            ! current perturbation (numpatch, nvar, DEF_DA_ENS_NUM)
   logical :: initialized = .false.                                  ! flag to indicate if is initialized

   ! soil moisture [perturbation parameters from SMAP L4_SM Algorithm (Table 2)]
   integer,  parameter :: nvar_sm = 10                               ! number of perturbed soil moisture layers
   real(r8), parameter :: tau_sm = 3.0                               ! correlation time scale in hours
   real(r8) :: phi_sm                                                ! AR(1) autocorrelation coefficient
   real(r8) :: sigma_eps_sm                                          ! standard deviation of noise in AR(1) process
   real(r8), dimension(nvar_sm) :: sigma_sm = (/ &
        0.105_r8, 0.166_r8, 0.102_r8, 6.61e-3_r8, 3.69e-3_r8, &
        1.22e-3_r8, 1.83e-3_r8, 2.61e-3_r8, 3.65e-3_r8, 4.55e-3_r8/)  ! std of perturbed SM [kg/m2]
   real(r8), dimension(nvar_sm, nvar_sm) :: C_sm = reshape([ &
        1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, 0.5_r8, 0.4_r8, 0.3_r8, 0.2_r8, 0.1_r8, &
        0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, 0.5_r8, 0.4_r8, 0.3_r8, 0.2_r8, &
        0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, 0.5_r8, 0.4_r8, 0.3_r8, &
        0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, 0.5_r8, 0.4_r8, &
        0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, 0.5_r8, &
        0.5_r8, 0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, 0.6_r8, &
        0.4_r8, 0.5_r8, 0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, 0.7_r8, &
        0.3_r8, 0.4_r8, 0.5_r8, 0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, 0.8_r8, &
        0.2_r8, 0.3_r8, 0.4_r8, 0.5_r8, 0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8, 0.9_r8, &
        0.1_r8, 0.2_r8, 0.3_r8, 0.4_r8, 0.5_r8, 0.6_r8, 0.7_r8, 0.8_r8, 0.9_r8, 1.0_r8], &
        shape=[nvar_sm, nvar_sm])                                     ! cross-correlation matrix between SM layers
   real(r8), allocatable :: r_prev_sm(:,:,:)                         ! previous perturbation (numpatch, nvar_sm, DEF_DA_ENS_NUM)
   real(r8), allocatable :: r_curr_sm(:,:,:)                         ! current perturbation (numpatch, nvar_sm, DEF_DA_ENS_NUM)

!-----------------------------------------------------------------------

CONTAINS

!-----------------------------------------------------------------------

   SUBROUTINE ensemble(deltim)

!-----------------------------------------------------------------------
      IMPLICIT NONE

      real(r8), intent(in) :: deltim

!------------------------ Local Variables ------------------------------
      integer  ::  np, i, j

      real(r8) :: cov_matrix(nvar, nvar)                      ! covariance matrix between perturbed forcing variables
      real(r8) :: L(nvar, nvar)                               ! Cholesky decomposition of correlation matrix
      integer  :: info                                        ! info flag for Cholesky decomposition
      real(r8) :: u1(DEF_DA_ENS_NUM/2), u2(DEF_DA_ENS_NUM/2)  ! uniform random variables
      real(r8) :: z(nvar, DEF_DA_ENS_NUM)                     ! standard normal random variables
      real(r8) :: mean_z(nvar)                                ! mean of perturbation (nvar)
      real(r8) :: std_z(nvar)                                 ! std of perturbation (nvar)
      real(r8) :: zxL(nvar, DEF_DA_ENS_NUM)                   ! correlated random variables (nvar, DEF_DA_ENS_NUM)

	      real(r8) :: z_sm(nvar_sm, DEF_DA_ENS_NUM)                ! standard normal random variables for SM
	      real(r8) :: mean_z_sm(nvar_sm)                          ! mean of perturbation for SM (nvar_sm)
	      real(r8) :: std_z_sm(nvar_sm)                           ! std of perturbation for SM (nvar_sm)
	      real(r8) :: cov_matrix_sm(nvar_sm, nvar_sm)             ! covariance matrix for SM
	      real(r8) :: L_sm(nvar_sm, nvar_sm)                      ! Cholesky decomposition for SM
	      real(r8) :: zxL_sm(nvar_sm, DEF_DA_ENS_NUM)             ! correlated random variables for SM
	      real(r8) :: a_sm(nvar_sm, DEF_DA_ENS_NUM)               ! temporary disturbed variables for SM layers

!-----------------------------------------------------------------------

      ! initialize persistent variables
      IF (.not. initialized) THEN
         allocate(r_prev(numpatch, nvar, DEF_DA_ENS_NUM))
         allocate(r_curr(numpatch, nvar, DEF_DA_ENS_NUM))
         allocate(r_prev_sm(numpatch, nvar_sm, DEF_DA_ENS_NUM))
         allocate(r_curr_sm(numpatch, nvar_sm, DEF_DA_ENS_NUM))
         r_prev = 0.0_r8
         r_curr = 0.0_r8
         r_prev_sm = 0.0_r8
         r_curr_sm = 0.0_r8
         initialized = .true.
      ENDIF

      ! calculate AR(1) parameters
      dt = deltim/3600
      phi = exp(-dt/tau_ar)
      sigma_eps = sqrt(1.0 - phi**2)
      phi_sm = exp(-dt/tau_sm)
      sigma_eps_sm = sqrt(1.0 - phi_sm**2)

      ! calculate covariance matrix by cross-correlation matrix and standard deviation
      cov_matrix = 0.0_r8
      DO i = 1, nvar
         DO j = 1, nvar
            cov_matrix(i,j) = C(i,j) * sigma(i) * sigma(j)
         ENDDO
      ENDDO

      ! perform Cholesky decomposition of covariance matrix
      L = cov_matrix
      CALL dpotrf('L', nvar, L, nvar, info)
      DO i = 1, nvar
         DO j = i+1, nvar
            L(i,j) = 0.0_r8
         ENDDO
      ENDDO
      IF (info /= 0) THEN
         print *, 'Error: Cholesky decomposition failed'
         stop
      ENDIF

      ! calculate covariance matrix for SM by cross-correlation matrix and standard deviation
      cov_matrix_sm = 0.0_r8
      DO i = 1, nvar_sm
         DO j = 1, nvar_sm
            cov_matrix_sm(i,j) = C_sm(i,j) * sigma_sm(i) * sigma_sm(j)
         ENDDO
      ENDDO

      ! perform Cholesky decomposition of SM covariance matrix
      L_sm = cov_matrix_sm
      CALL dpotrf('L', nvar_sm, L_sm, nvar_sm, info)
      DO i = 1, nvar_sm
         DO j = i+1, nvar_sm
            L_sm(i,j) = 0.0_r8
         ENDDO
      ENDDO
      IF (info /= 0) THEN
         print *, 'Error: Cholesky decomposition failed for SM'
         stop
      ENDIF

      ! Generate ensemble samples for forcing variables
      DO np = 1, numpatch
         ! generate disturbance ensemble samples ~ N(0, I)
         CALL random_seed()
         CALL random_number(u1)
         CALL random_number(u2)
         DO i = 1, DEF_DA_ENS_NUM/2
            u1(i) = max(u1(i), 1e-10)  ! ensure u1 is not zero
            z(1,i*2-1) = sqrt(-2.0*log(u1(i))) * cos(2.0*pi*u2(i))
            z(1,i*2)   = sqrt(-2.0*log(u1(i))) * sin(2.0*pi*u2(i))
         ENDDO
         CALL random_seed()
         CALL random_number(u1)
         CALL random_number(u2)
         DO i = 1, DEF_DA_ENS_NUM/2
            u1(i) = max(u1(i), 1e-10)
            z(2,i*2-1) = sqrt(-2.0*log(u1(i))) * cos(2.0*pi*u2(i))
            z(2,i*2)   = sqrt(-2.0*log(u1(i))) * sin(2.0*pi*u2(i))
         ENDDO
         CALL random_seed()
         CALL random_number(u1)
         CALL random_number(u2)
         DO i = 1, DEF_DA_ENS_NUM/2
            u1(i) = max(u1(i), 1e-10)
            z(3,i*2-1) = sqrt(-2.0*log(u1(i))) * cos(2.0*pi*u2(i))
            z(3,i*2)   = sqrt(-2.0*log(u1(i))) * sin(2.0*pi*u2(i))
         ENDDO
         CALL random_seed()
         CALL random_number(u1)
         CALL random_number(u2)
         DO i = 1, DEF_DA_ENS_NUM/2
            u1(i) = max(u1(i), 1e-10)
            z(4,i*2-1) = sqrt(-2.0*log(u1(i))) * cos(2.0*pi*u2(i))
            z(4,i*2)   = sqrt(-2.0*log(u1(i))) * sin(2.0*pi*u2(i))
         ENDDO

         ! normalize z to mean 0 and std 1
         DO i = 1, nvar
            mean_z(i) = sum(z(i, :))/DEF_DA_ENS_NUM
            std_z(i) = sqrt(sum((z(i, :) - mean_z(i))**2)/(DEF_DA_ENS_NUM - 1))
         ENDDO
         DO i = 1, nvar
            z(i,:) = (z(i,:)-mean_z(i))/std_z(i)
         ENDDO

         ! multiply by Cholesky factor to introduce correlation (z*L)
         CALL dgemm('N', 'N', nvar, DEF_DA_ENS_NUM, nvar, 1.0_r8, L, nvar, z, nvar, 0.0_r8, zxL, nvar)

         ! introduce correlation using AR(1) process
         DO i = 1, nvar
            DO j = 1, DEF_DA_ENS_NUM
               r_curr(np,i,j) = phi * r_prev(np,i,j) + sigma_eps * zxL(i,j)
            ENDDO
         ENDDO
         ! no AR(1) process, directly use correlated random variables
         ! r_curr(np,:,:) = zxL

         ! normalize the disturbance ensemble samples to mean 0
         mean_z = sum(r_curr(np,:,:), dim=2)/DEF_DA_ENS_NUM
         DO i = 1, nvar
            DO j = 1, DEF_DA_ENS_NUM
               r_curr(np,i,j) = r_curr(np,i,j) - mean_z(i)
            ENDDO
         ENDDO

         ! save current perturbation as previous perturbation for next time step
         r_prev = r_curr

         ! generate ensemble samples according different types
         DO j = 1, DEF_DA_ENS_NUM
            forc_prc_ens(j,np) = forc_prc(np) * exp(r_curr(np,1,j) - 0.5 * sigma(1)**2)
            forc_prl_ens(j,np) = forc_prl(np) * exp(r_curr(np,1,j) - 0.5 * sigma(1)**2)
            forc_sols_ens(j,np) = forc_sols(np) * exp(r_curr(np,2,j) - 0.5 * sigma(2)**2)
            forc_soll_ens(j,np) = forc_soll(np) * exp(r_curr(np,2,j) - 0.5 * sigma(2)**2)
            forc_solsd_ens(j,np) = forc_solsd(np) * exp(r_curr(np,2,j) - 0.5 * sigma(2)**2)
            forc_solld_ens(j,np) = forc_solld(np) * exp(r_curr(np,2,j) - 0.5 * sigma(2)**2)
            forc_frl_ens(j,np) = forc_frl(np) + r_curr(np,3,j)
            forc_t_ens(j,np) = forc_t(np) + r_curr(np,4,j)
         ENDDO

         IF (DEF_DA_ENS_SM) THEN
            ! generate disturbance ensemble samples ~ N(0, I) for SM layers
            DO i = 1, nvar_sm
               CALL random_seed()
               CALL random_number(u1)
               CALL random_number(u2)
               DO j = 1, DEF_DA_ENS_NUM/2
                  u1(j) = max(u1(j), 1e-10)
                  z_sm(i,j*2-1) = sqrt(-2.0*log(u1(j))) * cos(2.0*pi*u2(j))
                  z_sm(i,j*2)   = sqrt(-2.0*log(u1(j))) * sin(2.0*pi*u2(j))
               ENDDO
            ENDDO

            ! multiply by Cholesky factor to introduce correlation (z_sm * L_sm)
            CALL dgemm('N', 'N', nvar_sm, DEF_DA_ENS_NUM, nvar_sm, &
                       1.0_r8, L_sm, nvar_sm, z_sm, nvar_sm, 0.0_r8, zxL_sm, nvar_sm)

            ! no AR(1) process, directly use correlated random variables
            r_curr_sm(np,:,:) = zxL_sm

            ! generate ensemble samples for all SM layers and conserve water mass
            DO i = 1, nvar_sm
               DO j = 1, DEF_DA_ENS_NUM
                  a_sm(i,j) = wliq_soisno_ens(i,j,np) + r_curr_sm(np,i,j)
                  a_sm(i,j) = max(1e-10_r8, a_sm(i,j))
               ENDDO
            ENDDO

            ! move residual water to water table (mass conservation)
            DO j = 1, DEF_DA_ENS_NUM
               wa_ens(j, np) = wa_ens(j, np) - &
                    sum(wliq_soisno_ens(1:nvar_sm, j, np) - a_sm(:, j))
               wliq_soisno_ens(1:nvar_sm, j, np) = a_sm(:, j)
            ENDDO
         ENDIF
      ENDDO

   END SUBROUTINE ensemble

!------------------------------------------------------------------------------
! DESCRIPTION:
!   Initialize ensemble members with current state variables.
!   Called when simulation time == da_ststamp.
!------------------------------------------------------------------------------
   SUBROUTINE ensemble_state_init()
!------------------------------------------------------------------------------
      USE MOD_SPMD_Task
      IMPLICIT NONE
      integer :: i

      IF (p_is_worker) THEN
         DO i = 1, DEF_DA_ENS_NUM
            z_sno_ens(:, i, :) = z_sno
            dz_sno_ens(:, i, :) = dz_sno
            t_soisno_ens(:, i, :) = t_soisno
            wliq_soisno_ens(:, i, :) = wliq_soisno
            wice_soisno_ens(:, i, :) = wice_soisno
            smp_ens(:, i, :) = smp
            hk_ens(:, i, :) = hk
            t_grnd_ens(i, :) = t_grnd
            tleaf_ens(i, :) = tleaf
            ldew_ens(i, :) = ldew
            ldew_rain_ens(i, :) = ldew_rain
            ldew_snow_ens(i, :) = ldew_snow
            fwet_snow_ens(i, :) = fwet_snow
            sag_ens(i, :) = sag
            scv_ens(i, :) = scv
            snowdp_ens(i, :) = snowdp
            fveg_ens(i, :) = fveg
            fsno_ens(i, :) = fsno
            sigf_ens(i, :) = sigf
            green_ens(i, :) = green
            tlai_ens(i, :) = tlai
            lai_ens(i, :) = lai
            sai_ens(i, :) = sai
            tsai_ens(i, :) = tsai
            alb_ens(:, :, i, :) = alb
            ssun_ens(:, :, i, :) = ssun
            ssha_ens(:, :, i, :) = ssha
            ssoi_ens(:, :, i, :) = ssoi
            ssno_ens(:, :, i, :) = ssno
            thermk_ens(i, :) = thermk
            extkb_ens(i, :) = extkb
            extkd_ens(i, :) = extkd
            zwt_ens(i, :) = zwt
            wdsrf_ens(i, :) = wdsrf
            wa_ens(i, :) = wa
            wetwat_ens(i, :) = wetwat
            t_lake_ens(:, i, :) = t_lake
            lake_icefrac_ens(:, i, :) = lake_icefrac
            savedtke1_ens(i, :) = savedtke1
         ENDDO
      ENDIF
   END SUBROUTINE ensemble_state_init

!-----------------------------------------------------------------------

   SUBROUTINE init_soil_perturbation()

!-----------------------------------------------------------------------
! DESCRIPTION:
!   Initialize E3 soil hydraulic parameter perturbation.
!   Generates deterministic random z-values and computes per-patch sigma.
!   Called once before the first ensemble integration.
!-----------------------------------------------------------------------
      USE MOD_Vars_TimeInvariants, only: porsl, psi0, bsw, hksati, vf_sand, vf_clay, patchtype
      USE MOD_DA_Vars_TimeVariables
      USE MOD_Namelist, only: DEF_DA_SOIL_PTB_SEED, DEF_DA_SOIL_PTB_SCALE
      USE MOD_SPMD_Task
      IMPLICIT NONE

      integer :: iens, j, ipatch, i
      integer :: seed_size
      integer, allocatable :: seed(:)
      real(r8) :: sand_pct, clay_pct
      real(r8) :: u1, u2
      real(r8), allocatable :: u1_arr(:), u2_arr(:)

      IF (p_is_worker) THEN
         IF (numpatch > 0) THEN

            ! backup original soil parameters
            porsl_orig  = porsl
            psi0_orig   = psi0
            bsw_orig    = bsw
            hksati_orig = hksati
            vf_sand_orig = vf_sand
            vf_clay_orig = vf_clay

            ! compute per-patch per-layer sigma from sand/clay
            DO ipatch = 1, numpatch
               IF (patchtype(ipatch) <= 2) THEN  ! soil, urban, wetland only
                  DO i = 1, nl_soil
                     sand_pct = vf_sand_orig(i,ipatch) * 100.0_r8
                     clay_pct = vf_clay_orig(i,ipatch) * 100.0_r8

                     sigma_log_psi(i,ipatch)  = DEF_DA_SOIL_PTB_SCALE * 10.0_r8**(0.72_r8 - 0.0026_r8*(100.0_r8-(sand_pct+clay_pct)) + 0.0012_r8*clay_pct)
                     sigma_theta(i,ipatch)    = DEF_DA_SOIL_PTB_SCALE * (7.73_r8 - 0.073_r8*clay_pct) / 100.0_r8
                     sigma_b(i,ipatch)        = DEF_DA_SOIL_PTB_SCALE * (0.05_r8*clay_pct + 1.34_r8)
                     sigma_log_ksat(i,ipatch) = DEF_DA_SOIL_PTB_SCALE * 10.0_r8**(0.459_r8 + 0.00321_r8*(100.0_r8-(sand_pct+clay_pct)))
                  ENDDO
               ENDIF
            ENDDO

            ! generate deterministic z-values for all ensemble members
            CALL random_seed(size=seed_size)
            allocate(seed(seed_size))
            seed(:) = DEF_DA_SOIL_PTB_SEED
            CALL random_seed(put=seed)
            deallocate(seed)

            ! Box-Muller: generate DEF_DA_ENS_NUM * 4 independent N(0,1) values
            allocate(u1_arr(DEF_DA_ENS_NUM*2), u2_arr(DEF_DA_ENS_NUM*2))
            CALL random_number(u1_arr)
            CALL random_number(u2_arr)

            DO iens = 1, DEF_DA_ENS_NUM
               DO j = 1, 4
                  u1 = u1_arr((iens-1)*2 + (j-1)/2 + 1)
                  u2 = u2_arr((iens-1)*2 + (j-1)/2 + 1)
                  u1 = max(u1, 1e-10_r8)
                  IF (mod(j, 2) == 1) THEN
                     z_soil_ptb(iens,j) = sqrt(-2.0_r8*log(u1)) * cos(2.0_r8*pi*u2)
                  ELSE
                     z_soil_ptb(iens,j) = sqrt(-2.0_r8*log(u1)) * sin(2.0_r8*pi*u2)
                  ENDIF
               ENDDO
            ENDDO

            deallocate(u1_arr, u2_arr)
         ENDIF
      ENDIF

   END SUBROUTINE init_soil_perturbation

!-----------------------------------------------------------------------

   SUBROUTINE apply_soil_perturbation(iens)

!-----------------------------------------------------------------------
! DESCRIPTION:
!   Apply E3 soil hydraulic parameter perturbation for ensemble member ens_id.
!   Sets module-level porsl, psi0, bsw, hksati to perturbed values.
!-----------------------------------------------------------------------
      USE MOD_Vars_TimeInvariants, only: porsl, psi0, bsw, hksati, patchtype
      USE MOD_DA_Vars_TimeVariables
      IMPLICIT NONE

      integer, intent(in) :: iens

      integer :: ipatch, i
      real(r8) :: z_psi, z_theta, z_b, z_ksat

      z_psi   = z_soil_ptb(iens, 1)
      z_theta = z_soil_ptb(iens, 2)
      z_b     = z_soil_ptb(iens, 3)
      z_ksat  = z_soil_ptb(iens, 4)

      DO ipatch = 1, numpatch
         IF (patchtype(ipatch) <= 2) THEN  ! soil, urban, wetland only
            DO i = 1, nl_soil
               ! psi: log-space perturbation (psi0 is "(-) valued" in CoLM)
               psi0(i,ipatch) = -exp(log(abs(psi0_orig(i,ipatch))) + sigma_log_psi(i,ipatch) * z_psi)

               ! theta: raw-space additive
               porsl(i,ipatch)  = porsl_orig(i,ipatch) + sigma_theta(i,ipatch) * z_theta
               porsl(i,ipatch)  = max(0.01_r8, min(0.99_r8, porsl(i,ipatch)))

               ! b: raw-space additive
               bsw(i,ipatch)    = bsw_orig(i,ipatch) + sigma_b(i,ipatch) * z_b
               bsw(i,ipatch)    = max(1.0_r8, min(30.0_r8, bsw(i,ipatch)))

               ! Ksat: log-space perturbation
               hksati(i,ipatch) = exp(log(hksati_orig(i,ipatch)) + sigma_log_ksat(i,ipatch) * z_ksat)
               hksati(i,ipatch) = max(hksati(i,ipatch), 1.0e-10_r8)
            ENDDO
         ENDIF
      ENDDO

   END SUBROUTINE apply_soil_perturbation

!-----------------------------------------------------------------------
END MODULE MOD_DA_Ensemble
! #endif
