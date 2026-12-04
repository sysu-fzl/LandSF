#include <define.h>

! #ifdef DataAssimilation
MODULE MOD_DA_SM_Diff
!-----------------------------------------------------------------------------
! DESCRIPTION:
!    Data assimilation of surface soil moisture using diffusion model
!
! AUTHOR:
!   Zhilong Fan 01/2026: : Initial version
!-----------------------------------------------------------------------------
   USE MOD_Socket
   USE MOD_SPMD_Task
   USE MOD_SpatialMapping
   USE MOD_Namelist
   USE MOD_DataType
   USE MOD_LandPatch
   USE MOD_Pixelset
   USE MOD_Block
   USE MOD_Pixel
   USE MOD_Mesh
   USE MOD_Grid
   USE MOD_DA_Vars_TimeVariables
   USE MOD_HistGridded, only: ghist, mp2g_hist
   USE MOD_GridConcat

   IMPLICIT NONE
   SAVE

! public functions
   PUBLIC :: init_diff_map
   PUBLIC :: init_DA_SM_Diff
   PUBLIC :: run_DA_SM_Diff
   PUBLIC :: end_DA_SM_Diff
   PUBLIC :: ncio_read_block_real8_4d_time_diff
   PUBLIC :: map_smap_sm_to_patch
   PUBLIC :: flux_map
   PUBLIC :: gather_concat
   PUBLIC :: scatter_concat

    INTERFACE flux_map
        MODULE PROCEDURE flux_map_2d_diff
        MODULE PROCEDURE flux_map_3d_diff
        MODULE PROCEDURE flux_map_4d_diff
    END INTERFACE flux_map

! smap_sm observations
   real(r8), allocatable :: smap_sm(:)                       ! SMAP soil moisture observations
   integer,  allocatable :: smap_ii(:)                       ! i-th lat grid in SMAP grid of all obs
   integer,  allocatable :: smap_jj(:)                       ! j-th lon grid in SMAP grid of all obs

! public variables
! grid
   type(grid_type), public :: ghist_diff                             ! grid for soil moisture diffusion model
   type(spatial_mapping_type), public :: mp2g_diff                   ! mapping between patch to grid for soil moisture diffusion model

   PRIVATE

! local variables
!#############################################################################
! Universal variables
!#############################################################################
   ! time (UTC) at current step
   integer :: month, mday, hour                              ! month, day, hour of current step
   character(len=256) :: yearstr, monthstr, daystr, hourstr  ! string of year, month, day, hour
   integer :: idate_b, idate_e                               ! begin & end seconds since begin of current day (UTC)

   ! data assimilationf for soil moisture (input/output)
   real(r8), allocatable :: wliq_soi_ens_ori(:,:,:)          ! original soil liquid water content of top two layers (units: kg/m2)
   real(r8), allocatable :: wliq_soi_ens    (:,:,:)          ! soil liquid water content of top two layers (units: kg/m2 -> m3/m3)
   type(block_data_real8_4d) :: wliq_soi_ens_grid            ! soil liquid water content of top two layers on grid (units: kg/m2 -> m3/m3)
   type(block_data_real8_4d) :: wliq_soi_ens_grid_diff       ! soil liquid water content after diffusion on grid

!#############################################################################
! For SMAP observations
!#############################################################################
   ! file path
   character(len=256) :: file_smap                           ! SMAP observation file path
   character(len=256) :: file_grid_smap                      ! SMAP world grid file path
   ! DEBUG: debug file for socket sent/received data
   character(len=256) :: debug_file

   ! grid
   type(grid_type) :: grid_smap                              ! SMAP world grid
   type(spatial_mapping_type) :: mg2p_smap                   ! mapping between SMAP world grid to patch

   ! time variables used to determine whether has obs
   real(r8), allocatable :: smap_time(:)                     ! seconds of all obs since begin of current day (UTC)
   real(r8), allocatable :: dt_b_smap(:)                     ! delta time between SMAP and begin seconds of current day
   real(r8), allocatable :: dt_e_smap(:)                     ! delta time between SMAP and end seconds of current day

   ! observations (dimensions changes with time)
   real(r8), allocatable :: smap_lat(:)                      ! latitude of all obs
   real(r8), allocatable :: smap_lon(:)                      ! longitude of all obs

   ! logical variables
   logical :: has_smap_file                                  ! whether has file of SMAP at target hour
   logical :: has_smap_obs                                   ! whether has SMAP obs at current step

   ! observations (dimensions changes with time)
   integer :: num_smap_obs                                   ! number of all obs in current file
   integer :: num_smap_obs_domain                            ! number of all obs in simulation domain at current file

   ! for socket communication
   integer(c_int) :: sock_ret                                ! return value of socket functions

CONTAINS

!-----------------------------------------------------------------------------

   SUBROUTINE init_DA_SM_Diff()
      USE MOD_Spmd_Task
      USE MOD_Namelist, only: DEF_DA_obsdir, DEF_domain, DEF_DA_Diff_port, DEF_DA_Diff_addr_str, DEF_dir_history
      USE MOD_Socket
      IMPLICIT NONE

! ------------------------ Local Variables ------------------------------------
!-----------------------------------------------------------------------------

      ! create directory to store debug files for socket communication
      CALL system('mkdir -p ' // trim(adjustl(trim(DEF_dir_history) // '/debug_dir/')))

      ! initialize mapping between patch and grid for soil moisture diffusion model
      CALL init_diff_map()

   END SUBROUTINE init_DA_SM_Diff

!-----------------------------------------------------------------------------

   SUBROUTINE init_diff_map()
      USE MOD_Spmd_Task
      USE MOD_Namelist, only: DEF_DA_obsdir, DEF_domain
      USE MOD_NetCDFSerial
      USE MOD_LandPatch
      USE MOD_Pixelset
      IMPLICIT NONE

! ------------------------ Local Variables ------------------------------------
      real(r8), allocatable :: ghist_lat_center(:), ghist_lon_center(:)
      real(r8), allocatable :: lat_in(:), lon_in(:)
      logical, allocatable  :: lat_mask(:), lon_mask(:)
      integer :: ilat_min, ilat_max, ilon_min, ilon_max
      real(r8) :: south, north, west, east

!-----------------------------------------------------------------------------

      ! grid file path of EASE v2.0, 36km world grid
      file_grid_smap = trim(DEF_DA_obsdir)//'/grid/'//'/SMAP_L2_36km.nc'
      CALL grid_smap%define_from_file(file_grid_smap, 'latitude', 'longitude')

      ! map SMAP grid to patch
      CALL mg2p_smap%build_arealweighted(grid_smap, landpatch)

      ! grid for soil moisture diffusion model
      allocate(ghist_lat_center(ghist%nlat), ghist_lon_center(ghist%nlon))
      ghist_lat_center = (ghist%lat_s + ghist%lat_n) * 0.5d0
      ghist_lon_center = (ghist%lon_w + ghist%lon_e) * 0.5d0

      allocate(lat_mask(ghist%nlat), lon_mask(ghist%nlon))
      lat_mask = (ghist_lat_center(:) >= DEF_domain%edges) .and. (ghist_lat_center(:) <= DEF_domain%edgen)
      lon_mask = (ghist_lon_center(:) >= DEF_domain%edgew) .and. (ghist_lon_center(:) <= DEF_domain%edgee)

      lat_in = pack(ghist_lat_center, lat_mask)
      lon_in = pack(ghist_lon_center, lon_mask)

      IF (ghist%yinc == 1) THEN
         ! lat increasing
         ilat_min = findloc(lat_mask, .true., dim=1)
         ilat_max = findloc(lat_mask, .true., dim=1, back=.true.)
      ELSE
         ! lat decreasing
         ilat_min = findloc(lat_mask, .true., dim=1, back=.true.)
         ilat_max = findloc(lat_mask, .true., dim=1)
      ENDIF
      ilon_min = findloc(lon_mask, .true., dim=1)
      ilon_max = findloc(lon_mask, .true., dim=1, back=.true.)

      south = ghist%lat_s(ilat_min)
      north = ghist%lat_n(ilat_max)
      west  = ghist%lon_w(ilon_min)
      east  = ghist%lon_e(ilon_max)
      CALL ghist_diff%define_by_center(lat_in, lon_in, south, north, west, east)

      ! map grid to patch for soil moisture diffusion model
      CALL mp2g_diff%build_arealweighted(ghist_diff, landpatch)

      deallocate(ghist_lat_center, ghist_lon_center, lat_mask, lon_mask, lat_in, lon_in)

   END SUBROUTINE init_diff_map

!-----------------------------------------------------------------------------

   SUBROUTINE run_DA_SM_Diff(idate, deltim)
      USE MOD_HistGridded, only: mp2g_hist, hist_concat
      USE MOD_Forcing, only: forcmask_pch
      USE MOD_Vars_TimeInvariants, only: patchtype, patchclass, patchmask
      USE MOD_Const_Physical, only: denh2o, denice, tfrz
      USE MOD_Vars_Global
      USE MOD_Vars_TimeInvariants
      USE MOD_DA_Vars_TimeVariables
      USE MOD_NetCDFSerial, only: ncio_write_serial_real8_2d, ncio_write_serial_real8_3d, ncio_write_serial_real8_4d, &
         ncio_put_attr
      USE MOD_NETCDFBlock
      IMPLICIT NONE

!------------------------ Dummy Arguments ------------------------------------
      integer, intent(in) :: idate(3)
      real(r8), intent(in) :: deltim

!------------------------ Local Variables ------------------------------------
      integer  :: i, j, k
      integer  :: sdate(3)
      integer  :: iens, ipatch
      character(len=16) :: cdate
      type(block_data_real8_2d) :: sumarea
      real(r8), allocatable, target :: wliq_soi_ens_mdata(:,:,:,:), wliq_soi_mean_mdata(:,:,:), wliq_soi_std_mdata(:,:,:), wliq_soi_ens_mdata_recv(:,:,:,:)
      real(r8), allocatable :: delta_patch_ens(:,:,:)              ! grid-to-patch analysis increment (m3/m3)
      logical, allocatable :: filter(:)
      real(r8) :: eff_porsl                        ! effective porosity of each soil layer

      ! covert local time to UTC for single point
      sdate = idate
      CALL adj2begin(sdate)

      ! calculate year/month/day/hour of current step
      CALL julian2monthday(sdate(1), sdate(2), month, mday)
      hour = int(sdate(3)/3600)

      ! whether has file at target day
      write (yearstr , '(I4.4)') sdate(1)
      write (monthstr, '(I2.2)') month
      write (daystr  , '(I2.2)') mday
      write (hourstr , '(I2.2)') hour

      file_smap = trim(DEF_DA_obsdir)//'/SMAP_L2_SMP/processed/'//'/SMAP_L2_SM_P_'// &
          trim(yearstr)//'_'//trim(monthstr)//'_'//trim(daystr)//'_'//trim(hourstr)//'.nc'
      inquire (file=trim(file_smap), exist=has_smap_file)

      write(cdate,'(i4.4,"-",i2.2,"-",i2.2,"-",i2.2)') idate(1), month, mday, hour
      debug_file = trim(DEF_dir_history) // '/debug_dir/' // trim(DEF_CASE_NAME) // "_" // trim(cdate) // '_debug.nc'

      ! whether have obs at this time interval
      has_smap_obs = .false.
      IF (has_smap_file) THEN
          CALL ncio_read_bcast_serial(file_smap, 'time', smap_time)
          num_smap_obs = size(smap_time)
          idate_b = sdate(3)
          idate_e = sdate(3) + deltim
          allocate (dt_b_smap(num_smap_obs))
          allocate (dt_e_smap(num_smap_obs))
          dt_b_smap = smap_time - idate_b
          dt_e_smap = smap_time - idate_e
          IF (any(dt_b_smap >= 0 .and. dt_e_smap <= 0)) has_smap_obs = .true.
          deallocate (dt_b_smap)
          deallocate (dt_e_smap)
      ELSE
          has_smap_obs = .false.
      ENDIF

      ! check if there are obs in simulation domain
      IF (has_smap_obs) THEN
         CALL ncio_read_bcast_serial(file_smap, 'lat', smap_lat)
         CALL ncio_read_bcast_serial(file_smap, 'lon', smap_lon)
         CALL ncio_read_bcast_serial(file_smap, 'soil_moisture', smap_sm)
         CALL ncio_read_bcast_serial(file_smap, 'ii', smap_ii  )
         CALL ncio_read_bcast_serial(file_smap, 'jj', smap_jj  )

         num_smap_obs_domain = count(smap_lat(:) < DEF_domain%edgen .and. smap_lat(:) > DEF_domain%edges .and. &
                  smap_lon(:) > DEF_domain%edgew .and. smap_lon(:) < DEF_domain%edgee)
         IF (num_smap_obs_domain < 50) has_smap_obs = .false.

         ! print info of observations
         IF (p_is_master) THEN
            IF (has_smap_obs) THEN
               print *, '[CoLM-DA] Have SMAP observations:', trim(file_smap)
            ELSE
               print *, '[CoLM-DA] No SMAP observations.'
            ENDIF
         ENDIF
      ENDIF

      IF (has_smap_obs) THEN
         ! allocate filter for valid patches
         allocate(filter(numpatch))
         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               filter(:) = patchtype <= 2
               IF (DEF_forcing%has_missing_value) THEN
                  filter = filter .and. forcmask_pch
               ENDIF
               filter = filter .and. patchmask
            ENDIF
         ENDIF

         ! diffuse model related calculations
         IF (p_is_io) THEN
            CALL allocate_block_data(ghist, sumarea)
         ENDIF
         CALL mp2g_hist%get_sumarea (sumarea, filter)

         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               allocate (wliq_soi_ens    (2, DEF_DA_ENS_NUM, numpatch))
               allocate (wliq_soi_ens_ori(2, DEF_DA_ENS_NUM, numpatch))

               ! store original soil liquid water content of top two layers (units: kg/m2) for later use of moving residual water to water table
               wliq_soi_ens_ori = wliq_soisno_ens(1:2,:,:)

               ! convert soil liquid water content of top two layers from kg/m2 to m3/m3 for diffusion model
               DO iens = 1, DEF_DA_ENS_NUM
                  DO ipatch = 1, numpatch
                     IF (patchtype(ipatch) <= 2) THEN
                        wliq_soi_ens(1, iens, ipatch) = wliq_soisno_ens(1, iens, ipatch) / (denh2o * dz_soi(1))
                        wliq_soi_ens(2, iens, ipatch) = wliq_soisno_ens(2, iens, ipatch) / (denh2o * dz_soi(2))
                     ELSE
                        wliq_soi_ens(:, iens, ipatch) = spval
                     ENDIF
                  ENDDO
               ENDDO

            ENDIF
         ENDIF

         ! map patch data to grid blocks for socket communication (units: m3/m3)
         IF (p_is_io) THEN
            CALL allocate_block_data(ghist, wliq_soi_ens_grid, 2, DEF_DA_ENS_NUM)
         ENDIF
         CALL flux_map(wliq_soi_ens, ghist, mp2g_hist, sumarea, filter, wliq_soi_ens_grid, &
            lb1=1, ndim1=2, lb2=1, ndim2=DEF_DA_ENS_NUM)

         ! ---- DEBUG: write sent/received data to debug file ----
         IF (p_is_master) THEN
            allocate(wliq_soi_ens_mdata      (hist_concat%ginfo%nlon, hist_concat%ginfo%nlat, 2, DEF_DA_ENS_NUM))
            allocate(wliq_soi_ens_mdata_recv (hist_concat%ginfo%nlon, hist_concat%ginfo%nlat, 2, DEF_DA_ENS_NUM))
            allocate(wliq_soi_mean_mdata     (hist_concat%ginfo%nlon, hist_concat%ginfo%nlat, 2                ))
            allocate(wliq_soi_std_mdata      (hist_concat%ginfo%nlon, hist_concat%ginfo%nlat, 2                ))
            CALL system('rm -f ' // trim(debug_file))
            CALL define_da_input_grid_file(debug_file)
         END IF
         CALL gather_concat (hist_concat, wliq_soi_ens_grid, wliq_soi_ens_mdata )
         ! compute mean and std from ensemble data on master (avoid separate flux_map + gather_concat)
         IF (p_is_master) THEN
            DO i = 1, hist_concat%ginfo%nlon
               DO j = 1, hist_concat%ginfo%nlat
                  DO k = 1, 2
                     IF (wliq_soi_ens_mdata(i,j,k,1) /= spval) THEN
                        wliq_soi_mean_mdata(i,j,k) = sum(wliq_soi_ens_mdata(i,j,k,:)) / DEF_DA_ENS_NUM
                        wliq_soi_std_mdata(i,j,k) = sqrt( &
                           sum((wliq_soi_ens_mdata(i,j,k,:) - wliq_soi_mean_mdata(i,j,k))**2) / (DEF_DA_ENS_NUM - 1))
                     ELSE
                        wliq_soi_mean_mdata(i,j,k) = spval
                        wliq_soi_std_mdata(i,j,k)  = spval
                     ENDIF
                  ENDDO
               ENDDO
            ENDDO
         ENDIF
         IF (p_is_master) THEN
            CALL ncio_write_serial_real8_4d(debug_file, 'f2p_wliq_soisno_ens', &
                 wliq_soi_ens_mdata, 'lon', 'lat', 'soilsnow', 'ens')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens', 'long_name', &
                 'ensemble of liquid water in soil layers')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens', 'units', 'm3/m3')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens', 'missing_value', spval)

            CALL ncio_write_serial_real8_3d(debug_file, 'f2p_wliq_soisno_ens_mean', &
                 wliq_soi_mean_mdata, 'lon', 'lat', 'soilsnow')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_mean', 'long_name', &
                 'ensemble mean of liquid water in soil layers')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_mean', 'units', 'm3/m3')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_mean', 'missing_value', spval)

            CALL ncio_write_serial_real8_3d(debug_file, 'f2p_wliq_soisno_ens_std', &
                 wliq_soi_std_mdata, 'lon', 'lat', 'soilsnow')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_std', 'long_name', &
                 'ensemble std of liquid water in soil layers')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_std', 'units', 'm3/m3')
            CALL ncio_put_attr (debug_file, 'f2p_wliq_soisno_ens_std', 'missing_value', spval)
         END IF
         ! -----------------------------------

         ! socket communication
         IF (p_is_master) THEN
            CALL socket_communication_with_python(sdate(1), month, mday, hour, wliq_soi_ens_mdata, wliq_soi_mean_mdata, wliq_soi_std_mdata, wliq_soi_ens_mdata_recv)
            CALL ncio_write_serial_real8_4d(debug_file, 'p2f_wliq_soisno_ens_recv', &
                 wliq_soi_ens_mdata_recv, 'lon', 'lat', 'soilsnow', 'ens')
            CALL ncio_put_attr (debug_file, 'p2f_wliq_soisno_ens_recv', 'long_name', &
                 'ensemble from diffusion model of liquid water in soil layers')
            CALL ncio_put_attr (debug_file, 'p2f_wliq_soisno_ens_recv', 'units', 'm3/m3')
            CALL ncio_put_attr (debug_file, 'p2f_wliq_soisno_ens_recv', 'missing_value', spval)
         ENDIF

         ! convert received absolute grid values to analysis increment:
         ! delta = recv - send, only where both are valid
         ! (invalid: send == spval on Fortran side, recv < 0.0 on Python side;
         !  recv is the Python missing value and can only be checked as < 0.0
         !  due to possible precision loss over the socket)
         ! Invalid points get delta = 0.0 (NOT spval): grid2pset interpolates by
         ! area-weighted average without masking, so spval would contaminate
         ! neighboring patches; delta = 0 keeps those patches unchanged.
         IF (p_is_master) THEN
            WHERE (wliq_soi_ens_mdata /= spval .and. wliq_soi_ens_mdata_recv >= 0.0)
               wliq_soi_ens_mdata_recv = wliq_soi_ens_mdata_recv - wliq_soi_ens_mdata
            ELSEWHERE
               wliq_soi_ens_mdata_recv = 0.0
            ENDWHERE
         ENDIF

         ! scatter the received increment to ghist blocks and map to patch
         IF (p_is_io) THEN
            CALL allocate_block_data(ghist, wliq_soi_ens_grid_diff, 2, DEF_DA_ENS_NUM)
         ENDIF
         CALL scatter_concat(hist_concat, wliq_soi_ens_mdata_recv, wliq_soi_ens_grid_diff)

         ! map grid increment to patch
         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               allocate (delta_patch_ens(2, DEF_DA_ENS_NUM, numpatch))
            ENDIF
         ENDIF
         CALL mp2g_hist%grid2pset(wliq_soi_ens_grid_diff, 2, DEF_DA_ENS_NUM, delta_patch_ens)
         CALL mpi_barrier (p_comm_glb, p_err)

         ! add analysis increment to original soil liquid water content and convert from m3/m3 back to kg/m2
         ! (wliq_soi_ens still holds the pre-assimilation values; delta_patch_ens holds the grid increment
         !  mapped to patch, so sub-grid patch heterogeneity is preserved)
         ! Only patches actually affected by assimilation (delta of layer 1 /= 0) are written back and
         ! clamped; untouched patches keep their original state exactly, so assimilation does not
         ! modify grid points far from the observation track.
         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               DO iens = 1, DEF_DA_ENS_NUM
                  DO ipatch = 1, numpatch
                     IF (patchtype(ipatch) <= 2 .and. delta_patch_ens(1, iens, ipatch) /= 0.0_r8) THEN
                        wliq_soisno_ens(1, iens, ipatch) = (wliq_soi_ens(1, iens, ipatch) + delta_patch_ens(1, iens, ipatch)) * (denh2o * dz_soi(1))
                        wliq_soisno_ens(2, iens, ipatch) = (wliq_soi_ens(2, iens, ipatch) + delta_patch_ens(2, iens, ipatch)) * (denh2o * dz_soi(2))

                        ! limit the soil liquid and ice water in a reasonable range
                        DO i = 1, 2
                           ! lower bound
                           wliq_soisno_ens(i, iens, ipatch) = max(0.0d0, wliq_soisno_ens(i, iens, ipatch))
                           wice_soisno_ens(i, iens, ipatch) = max(0.0d0, wice_soisno_ens(i, iens, ipatch))
                           IF (wliq_soisno_ens(i, iens, ipatch) == 0.0 .and. wice_soisno_ens(i, iens, ipatch) == 0.0) THEN
                              IF (t_soisno_ens(i, iens, ipatch) - tfrz < -5.0) THEN
                                 wice_soisno_ens(i, iens, ipatch) = 1e-10
                              ELSE
                                 wliq_soisno_ens(i, iens, ipatch) = 1e-10
                              ENDIF
                           ENDIF

                           ! upper bound
                           wliq_soisno_ens(i, iens, ipatch) = min(porsl(i, ipatch)*(dz_soi(i)*denh2o), wliq_soisno_ens(i, iens, ipatch))
                           eff_porsl = max(0.0d0, porsl(i, ipatch) - wliq_soisno_ens(i, iens, ipatch)/(dz_soi(i)*denh2o))
                           wice_soisno_ens(i, iens, ipatch) = min(eff_porsl*(dz_soi(i)*denice), wice_soisno_ens(i, iens, ipatch))
                        ENDDO
                     ENDIF
                  ENDDO
               ENDDO
            ENDIF

            ! move residual water to water table
            wa_ens(:,:) = wa_ens(:,:) - sum(wliq_soisno_ens(1:2,:,:) - wliq_soi_ens_ori(:,:,:), dim=1)
         ENDIF

         IF (allocated(wliq_soi_ens_mdata        )) deallocate (wliq_soi_ens_mdata        )
         IF (allocated(wliq_soi_mean_mdata       )) deallocate (wliq_soi_mean_mdata       )
         IF (allocated(wliq_soi_std_mdata        )) deallocate (wliq_soi_std_mdata        )
         IF (allocated(wliq_soi_ens_mdata_recv   )) deallocate (wliq_soi_ens_mdata_recv   )
         IF (allocated(wliq_soi_ens              )) deallocate (wliq_soi_ens              )
         IF (allocated(delta_patch_ens           )) deallocate (delta_patch_ens           )
         IF (allocated(wliq_soi_ens_ori          )) deallocate (wliq_soi_ens_ori          )
         IF (allocated(wliq_soi_ens_grid%blk     )) deallocate (wliq_soi_ens_grid%blk     )
         IF (allocated(wliq_soi_ens_grid_diff%blk)) deallocate (wliq_soi_ens_grid_diff%blk)
         IF (allocated(sumarea%blk               )) deallocate (sumarea%blk               )
         IF (allocated(filter                    )) deallocate (filter                    )

      ENDIF

      ! cleanup SMAP observation arrays
      IF (allocated(smap_time)) deallocate(smap_time)
      IF (allocated(smap_lat )) deallocate(smap_lat )
      IF (allocated(smap_sm  )) deallocate(smap_sm  )
      IF (allocated(smap_ii  )) deallocate(smap_ii  )
      IF (allocated(smap_jj  )) deallocate(smap_jj  )

   END SUBROUTINE run_DA_SM_Diff

!-----------------------------------------------------------------------------

   SUBROUTINE socket_communication_with_python(year, month, day, hour, ens_mdata_send, mean_mdata, std_mdata, ens_mdata_recv)
      USE MOD_Socket
      USE MOD_NetCDFSerial
      IMPLICIT NONE
      integer, intent(in) :: year, month, day, hour
      real(r8), target, intent(in)  :: ens_mdata_send(:,:,:,:), mean_mdata(:,:,:), std_mdata(:,:,:)
      real(r8), target, intent(out) :: ens_mdata_recv(:,:,:,:)

      ! Local variables
      logical :: recv_val
      integer :: ret_arr(4)
      integer :: nlon, nlat, nens, nlayer

      CALL send_bool(client_sock_fd, .true., sock_ret)
      IF (sock_ret < 0) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to send start signal to Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      print *, '[MOD_DA_SM_Diff] Sent start signal to Python script.'

      CALL send_int(client_sock_fd, year , ret_arr(1))
      CALL send_int(client_sock_fd, month, ret_arr(2))
      CALL send_int(client_sock_fd, day  , ret_arr(3))
      CALL send_int(client_sock_fd, hour , ret_arr(4))
      IF (any(ret_arr < 0)) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to send date info (year-month-day-hour) to Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      write(*, "('  [MOD_DA_SM_Diff] Sent date info (year-month-day-hour): ', i4.4, '-', i2.2, '-', i2.2, '-', i2.2)") year, month, day, hour

      nlon   = size(ens_mdata_send, dim=1)
      nlat   = size(ens_mdata_send, dim=2)
      nlayer = size(ens_mdata_send, dim=3)
      nens   = size(ens_mdata_send, dim=4)
      CALL send_int(client_sock_fd, nlon  , ret_arr(1))
      CALL send_int(client_sock_fd, nlat  , ret_arr(2))
      CALL send_int(client_sock_fd, nlayer, ret_arr(3))
      CALL send_int(client_sock_fd, nens  , ret_arr(4))
      IF (any(ret_arr < 0)) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to send array shape to Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      write(*, "('  [MOD_DA_SM_Diff] Sent array shape (nlon, nlat, nlayer, nens): (', i0, ', ', i0, ', ', i0, ', ', i0, ')')") &
         nlon, nlat, nlayer, nens

      CALL send_array_real8_4d(client_sock_fd, ens_mdata_send, ret_arr(1))
      CALL send_array_real8_3d(client_sock_fd, mean_mdata    , ret_arr(2))
      CALL send_array_real8_3d(client_sock_fd, std_mdata     , ret_arr(3))
      IF (any(ret_arr < 0)) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to send data arrays to Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      print *, '[MOD_DA_SM_Diff] Sent ensemble, mean, and std data arrays to Python script.'

      ! receive results from diffusion model
      CALL recv_array_real8_4d(client_sock_fd, ens_mdata_recv, sock_ret)
      IF (sock_ret < 0) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to receive ensemble data array from Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      print *, '[MOD_DA_SM_Diff] Received ensemble data array from Python script.'

      ! receive completion signal
      CALL recv_bool(client_sock_fd, recv_val, sock_ret)
      IF (sock_ret < 0) THEN
         print *, '[MOD_DA_SM_Diff] Error: Failed to receive completion signal from Python script! Check socket communication.'
         CALL CoLM_stop()
      ENDIF
      print *, '[MOD_DA_SM_Diff] Received completion signal from Python script: ', recv_val
      IF (.not. recv_val) THEN
         print *, '[MOD_DA_SM_Diff] Warning: Python script reported failure in processing! Check Python script for details.'
         CALL CoLM_stop()
      ENDIF

   END SUBROUTINE socket_communication_with_python

!-----------------------------------------------------------------------------

   SUBROUTINE end_DA_SM_Diff()
      USE MOD_Socket
!-----------------------------------------------------------------------------
      IMPLICIT NONE

!-----------------------------------------------------------------------------

      ! Send end signal to Python script (socket closing is handled in CoLM.F90)
      IF (p_is_master) THEN
         IF (client_sock_fd > 0) THEN
            CALL send_bool(client_sock_fd, .false., sock_ret)  ! send signal to Python script to indicate end of communication
            print *, '[MOD_DA_SM_Diff] Sent end signal to Python script.'
         ENDIF
      ENDIF

   END SUBROUTINE end_DA_SM_Diff

!-----------------------------------------------------------------------------

   SUBROUTINE define_da_input_grid_file(filename)
      USE MOD_HistGridded, only: hist_concat
      USE MOD_NetCDFSerial
      IMPLICIT NONE

      character(len=*), intent(in) :: filename

      ! Local variables
      logical :: fexists

      inquire (file=trim(filename), exist=fexists)
      IF (.not. fexists) THEN
         CALL ncio_create_file(trim(filename))
         CALL ncio_define_dimension(filename, 'time', 0)
         CALL ncio_define_dimension(filename, 'lat', hist_concat%ginfo%nlat)
         CALL ncio_define_dimension(filename, 'lon', hist_concat%ginfo%nlon)

         CALL ncio_define_dimension(filename, 'ens', DEF_DA_ENS_NUM)
         CALL ncio_define_dimension(filename, 'soilsnow', 2)

         CALL ncio_write_serial (filename, 'lat', hist_concat%ginfo%lat_c, 'lat')
         CALL ncio_put_attr (filename, 'lat', 'long_name', 'latitude')
         CALL ncio_put_attr (filename, 'lat', 'units', 'degrees_north')

         CALL ncio_write_serial (filename, 'lon', hist_concat%ginfo%lon_c, 'lon')
         CALL ncio_put_attr (filename, 'lon', 'long_name', 'longitude')
         CALL ncio_put_attr (filename, 'lon', 'units', 'degrees_east')

         CALL ncio_write_serial (filename, 'lat_s', hist_concat%ginfo%lat_s, 'lat')
         CALL ncio_write_serial (filename, 'lat_n', hist_concat%ginfo%lat_n, 'lat')
         CALL ncio_write_serial (filename, 'lon_w', hist_concat%ginfo%lon_w, 'lon')
         CALL ncio_write_serial (filename, 'lon_e', hist_concat%ginfo%lon_e, 'lon')
      END IF

!-----------------------------------------------------------------------------

   END SUBROUTINE define_da_input_grid_file

!-----------------------------------------------------------------------------

   SUBROUTINE ncio_read_block_real8_4d_time_diff (filename, dataname, grid, ndim1, ndim2, itime, rdata)

      USE netcdf
      USE MOD_Block
      USE MOD_Grid
      USE MOD_DataType
      USE MOD_SPMD_Task
      USE MOD_NetCDFSerial
      IMPLICIT NONE

      character (len=*), intent(in) :: filename
      character (len=*), intent(in) :: dataname
      type (grid_type),  intent(in) :: grid
      integer, intent(in) :: ndim1, ndim2, itime
      type (block_data_real8_4d), intent(inout) :: rdata

      ! Local variables
      integer :: iblk, jblk, ndims(4), start5(5), count5(5), start_mem
      integer :: ncid, varid
      integer :: iblkme
      integer :: i1, i2
      real(r8), allocatable :: tdata(:,:,:,:)

         IF (p_is_io) THEN

            CALL check_ncfile_exist (filename)
            CALL nccheck (nf90_open(trim(filename), NF90_NOWRITE, ncid) ,trace=trim(filename)//' cannot open')
            CALL nccheck (nf90_inq_varid(ncid, trim(dataname), varid) ,trace=trim(dataname)//' in file '//trim(filename))

            DO iblkme = 1, gblock%nblkme
               iblk = gblock%xblkme(iblkme)
               jblk = gblock%yblkme(iblkme)

               ndims = (/grid%xcnt(iblk), grid%ycnt(jblk), ndim1, ndim2/)
               IF (any(ndims == 0)) CYCLE

               start5 = (/grid%xdsp(iblk)+1, grid%ydsp(jblk)+1, 1, 1, itime/)
               count5(1) = min(grid%xcnt(iblk), grid%nlon-grid%xdsp(iblk))
               count5(2) = grid%ycnt(jblk)
               count5(3) = ndim1
               count5(4) = ndim2
               count5(5) = 1
               allocate (tdata(count5(1), count5(2), count5(3), count5(4)))
               IF (count5(1) == grid%xcnt(iblk)) THEN
                  CALL nccheck (nf90_get_var(ncid, varid, tdata, &
                     start5, count5) ,trace=trim(filename))
               ELSE
                  CALL nccheck (nf90_get_var(ncid, varid, tdata(1:count5(1),:,:,:), start5, count5) )

                  start5(1) = 1
                  start_mem = count5(1) + 1
                  count5(1) = grid%xdsp(iblk) + grid%xcnt(iblk) - grid%nlon
                  CALL nccheck (nf90_get_var(ncid, varid, &
                     tdata(start_mem:ndims(1),:,:,:), start5, count5) )
               ENDIF
               DO i1 = 1, ndim1
                  DO i2 = 1, ndim2
                     rdata%blk(iblk,jblk)%val(i1,i2,:,:) = tdata(:,:,i1,i2)
                  ENDDO
               ENDDO
               deallocate (tdata)

            ENDDO

            CALL nccheck( nf90_close(ncid) )

         ENDIF

   END SUBROUTINE ncio_read_block_real8_4d_time_diff

!-----------------------------------------------------------------------------

   SUBROUTINE flux_map_2d_diff (vector, grid, spmap, sumarea, filter, flux_xy_2d)

   USE MOD_Block
   USE MOD_Vars_Global, only: spval
   IMPLICIT NONE

   real(r8), intent(inout) :: vector(:)
   type(grid_type), intent(in) :: grid
   type(spatial_mapping_type), intent(in) :: spmap
   type(block_data_real8_2d), intent(in) :: sumarea
   logical, intent(in) :: filter(:)
   type(block_data_real8_2d), intent(inout) :: flux_xy_2d

   integer :: iblkme, xblk, yblk, xloc, yloc

      IF (p_is_io) THEN
         CALL allocate_block_data (grid, flux_xy_2d)
      ENDIF

      CALL spmap%pset2grid (vector, flux_xy_2d, spv = spval, msk = filter)

      IF (p_is_io) THEN
         DO iblkme = 1, gblock%nblkme
            xblk = gblock%xblkme(iblkme)
            yblk = gblock%yblkme(iblkme)

            DO yloc = 1, grid%ycnt(yblk)
               DO xloc = 1, grid%xcnt(xblk)

                  IF (sumarea%blk(xblk,yblk)%val(xloc,yloc) > 0.00001) THEN
                     IF (flux_xy_2d%blk(xblk,yblk)%val(xloc,yloc) /= spval) THEN
                        flux_xy_2d%blk(xblk,yblk)%val(xloc,yloc) &
                           = flux_xy_2d%blk(xblk,yblk)%val(xloc,yloc) &
                           / sumarea%blk(xblk,yblk)%val(xloc,yloc)
                     ENDIF
                  ELSE
                     flux_xy_2d%blk(xblk,yblk)%val(xloc,yloc) = spval
                  ENDIF

               ENDDO
            ENDDO

         ENDDO
      ENDIF

   END SUBROUTINE flux_map_2d_diff

!-----------------------------------------------------------------------------

   SUBROUTINE flux_map_3d_diff (vector, grid, spmap, sumarea, filter, flux_xy_3d, ndim1, lb1)

   USE MOD_Block
   USE MOD_Vars_Global, only: spval
   IMPLICIT NONE

   real(r8), intent(inout) :: vector(:,:)
   type(grid_type), intent(in) :: grid
   type(spatial_mapping_type), intent(in) :: spmap
   type(block_data_real8_2d), intent(in) :: sumarea
   logical, intent(in) :: filter(:)
   type(block_data_real8_3d), intent(inout) :: flux_xy_3d
   integer, intent(in) :: ndim1, lb1

   integer :: iblkme, xblk, yblk, xloc, yloc, i1

      IF (p_is_io) THEN
         CALL allocate_block_data (grid, flux_xy_3d, ndim1, lb1)
      ENDIF

      CALL spmap%pset2grid (vector, flux_xy_3d, spv = spval, msk = filter)

      IF (p_is_io) THEN
         DO iblkme = 1, gblock%nblkme
            xblk = gblock%xblkme(iblkme)
            yblk = gblock%yblkme(iblkme)

            DO yloc = 1, grid%ycnt(yblk)
               DO xloc = 1, grid%xcnt(xblk)

                  IF (sumarea%blk(xblk,yblk)%val(xloc,yloc) > 0.00001) THEN
                     DO i1 = flux_xy_3d%lb1, flux_xy_3d%ub1
                        IF (flux_xy_3d%blk(xblk,yblk)%val(i1,xloc,yloc) /= spval) THEN
                           flux_xy_3d%blk(xblk,yblk)%val(i1,xloc,yloc) &
                              = flux_xy_3d%blk(xblk,yblk)%val(i1,xloc,yloc) &
                              / sumarea%blk(xblk,yblk)%val(xloc,yloc)
                        ENDIF
                     ENDDO
                  ELSE
                     flux_xy_3d%blk(xblk,yblk)%val(:,xloc,yloc) = spval
                  ENDIF

               ENDDO
            ENDDO

         ENDDO
      ENDIF

   END SUBROUTINE flux_map_3d_diff

!-----------------------------------------------------------------------------

   SUBROUTINE flux_map_4d_diff (vector, grid, spmap, sumarea, filter, flux_xy_4d, lb1, ndim1, lb2, ndim2)

   USE MOD_Block
   USE MOD_Vars_Global, only: spval
   IMPLICIT NONE

   real(r8), intent(inout) :: vector(:,:,:)
   type(grid_type), intent(in) :: grid
   type(spatial_mapping_type), intent(in) :: spmap
   type(block_data_real8_2d), intent(in) :: sumarea
   logical, intent(in) :: filter(:)
   type(block_data_real8_4d), intent(inout) :: flux_xy_4d
   integer, intent(in) :: lb1, ndim1, lb2, ndim2

   integer :: iblkme, xblk, yblk, xloc, yloc, i1, i2

      IF (p_is_io) THEN
         CALL allocate_block_data (grid, flux_xy_4d, ndim1, ndim2, lb1=lb1, lb2=lb2)
      ENDIF

      CALL spmap%pset2grid (vector, flux_xy_4d, spv = spval, msk = filter)

      IF (p_is_io) THEN
         DO iblkme = 1, gblock%nblkme
            xblk = gblock%xblkme(iblkme)
            yblk = gblock%yblkme(iblkme)

            DO yloc = 1, grid%ycnt(yblk)
               DO xloc = 1, grid%xcnt(xblk)

                  IF (sumarea%blk(xblk,yblk)%val(xloc,yloc) > 0.00001) THEN
                     DO i1 = flux_xy_4d%lb1, flux_xy_4d%ub1
                        DO i2 = flux_xy_4d%lb2, flux_xy_4d%ub2
                           IF (flux_xy_4d%blk(xblk,yblk)%val(i1,i2,xloc,yloc) /= spval) THEN
                              flux_xy_4d%blk(xblk,yblk)%val(i1,i2,xloc,yloc) &
                                 = flux_xy_4d%blk(xblk,yblk)%val(i1,i2,xloc,yloc) &
                                 / sumarea%blk(xblk,yblk)%val(xloc,yloc)
                           ENDIF
                        ENDDO
                     ENDDO
                  ELSE
                     flux_xy_4d%blk(xblk,yblk)%val(:,:,xloc,yloc) = spval
                  ENDIF
               ENDDO
            ENDDO

         ENDDO
      ENDIF

   END SUBROUTINE flux_map_4d_diff


!-----------------------------------------------------------------------------
!
   SUBROUTINE map_smap_sm_to_patch(smap_sm_in, smap_ii_in, smap_jj_in, n_obs, smap_patch)

      ! smap_sm_in: SMAP soil moisture observations (1D array, n_obs)
      ! smap_ii_in: i-th lat grid index in SMAP grid (1D array, n_obs)
      ! smap_jj_in: j-th lon grid index in SMAP grid (1D array, n_obs)
      ! n_obs: number of observations
      ! smap_patch: output, SMAP SM mapped to patch (1D array)
      ! debug_smap_grid_file: optional, if present, output smap_grid_block to file for debugging
      USE MOD_Vars_Global, only: spval
      USE MOD_NetCDFSerial, only: ncio_write_serial_real8_2d
      IMPLICIT NONE

!------------------------ Dummy Arguments ------------------------------------
      real(r8), intent(in) :: smap_sm_in(:)
      integer, intent(in) :: smap_ii_in(:)
      integer, intent(in) :: smap_jj_in(:)
      integer, intent(in) :: n_obs
      real(r8), intent(inout) :: smap_patch(:)

!------------------------ Local Variables ------------------------------------
      integer :: i, ib, jb, il, jl
      type(block_data_real8_2d) :: smap_grid_block

!-----------------------------------------------------------------------------

      ! Step 1: put 1D obs onto grid_smap block structure
      IF (p_is_io) THEN
         CALL allocate_block_data(grid_smap, smap_grid_block)
         CALL flush_block_data(smap_grid_block, spval)

         DO i = 1, n_obs
            ib = grid_smap%xblk(smap_jj_in(i))
            jb = grid_smap%yblk(smap_ii_in(i))
            il = grid_smap%xloc(smap_jj_in(i))
            jl = grid_smap%yloc(smap_ii_in(i))

            IF (ib /= 0 .and. jb /= 0) THEN
               IF (gblock%pio(ib, jb) == p_iam_glb) THEN
                  smap_grid_block%blk(ib, jb)%val(il, jl) = smap_sm_in(i)
               ENDIF
            ENDIF
         ENDDO
      ENDIF

      ! Step 2: grid_smap block -> patch (interpolation, via mg2p_smap)
      CALL mg2p_smap%grid2pset(smap_grid_block, smap_patch)

      IF (p_is_worker .and. numpatch > 0) THEN
         WHERE (smap_patch < 0.0_r8) smap_patch = spval
      ENDIF

   END SUBROUTINE map_smap_sm_to_patch

!-----------------------------------------------------------------------------
! for debug smap grid file, can be deleted after confirming the correctness of grid mapping
!-----------------------------------------------------------------------------

   SUBROUTINE define_smap_grid_file(filename, grid)
      ! Define a grid file for SMAP grid (for debugging)
      USE MOD_NetCDFSerial
      IMPLICIT NONE

      character(len=*), intent(in) :: filename
      type(grid_type), intent(in) :: grid

      ! Local variables
      logical :: fexists
      real(r8), allocatable :: lat_c(:), lon_c(:)
      integer :: i

      inquire (file=trim(filename), exist=fexists)
      IF (.not. fexists) THEN
         CALL ncio_create_file(trim(filename))

         ! Calculate center coordinates
         allocate(lat_c(grid%nlat))
         allocate(lon_c(grid%nlon))
         DO i = 1, grid%nlat
            lat_c(i) = (grid%lat_s(i) + grid%lat_n(i)) * 0.5d0
         ENDDO
         DO i = 1, grid%nlon
            lon_c(i) = (grid%lon_w(i) + grid%lon_e(i)) * 0.5d0
         ENDDO

         CALL ncio_define_dimension(filename, 'lat', grid%nlat)
         CALL ncio_define_dimension(filename, 'lon', grid%nlon)

         CALL ncio_write_serial (filename, 'lat', lat_c, 'lat')
         CALL ncio_put_attr (filename, 'lat', 'long_name', 'latitude')
         CALL ncio_put_attr (filename, 'lat', 'units', 'degrees_north')

         CALL ncio_write_serial (filename, 'lon', lon_c, 'lon')
         CALL ncio_put_attr (filename, 'lon', 'long_name', 'longitude')
         CALL ncio_put_attr (filename, 'lon', 'units', 'degrees_east')

         CALL ncio_write_serial (filename, 'lat_s', grid%lat_s, 'lat')
         CALL ncio_write_serial (filename, 'lat_n', grid%lat_n, 'lat')
         CALL ncio_write_serial (filename, 'lon_w', grid%lon_w, 'lon')
         CALL ncio_write_serial (filename, 'lon_e', grid%lon_e, 'lon')

         deallocate(lat_c, lon_c)
      END IF

   END SUBROUTINE define_smap_grid_file

!-----------------------------------------------------------------------------

END MODULE MOD_DA_SM_Diff
! #endif
