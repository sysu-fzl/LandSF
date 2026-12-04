#include <define.h>

! #ifdef DataAssimilation
MODULE MOD_DA_SM_Retrieval
!-----------------------------------------------------------------------------
! DESCRIPTION:
!    Data assimilation of SMAP Level 2 soil moisture using LETKF
!    Direct assimilation of soil moisture (m3/m3) without RTM forward model
!
! AUTHOR:
!   Zhilong Fan, 04/2026: Initial version based on MOD_DA_SM and MOD_DA_SM_Diff
!-----------------------------------------------------------------------------

   USE MOD_DataType
   USE MOD_SpatialMapping
   USE MOD_DA_EnKF
   USE MOD_DA_Vars_TimeVariables
   USE MOD_Vars_Global, only: pi, nl_soil, maxsnl
   USE MOD_LandPatch
   USE MOD_Block
   USE MOD_Namelist
   USE MOD_Pixelset
   USE MOD_Pixel
   USE MOD_Mesh
   USE MOD_Const_Physical, only: tfrz
   IMPLICIT NONE
   SAVE

! public functions
   PUBLIC :: init_DA_SM_Retrieval
   PUBLIC :: run_DA_SM_Retrieval
   PUBLIC :: end_DA_SM_Retrieval

   PRIVATE

! local variables
!#############################################################################
! Universal variables
!#############################################################################
   ! time (UTC) at current step
   integer :: month, mday, hour                              ! month, day, hour of current step
   character(len=256) :: yearstr, monthstr, daystr           ! string of year, month, day, hour, doy
   character(len=256) :: hourstr, doystr                     ! string of year, month, day, hour, doy
   integer :: idate_b, idate_e                               ! begin & end seconds since begin of current day (UTC)

   integer :: num_obs_p
   ! mask water
   logical, allocatable :: filter(:)                         ! to mask the water

   ! logical
   logical, allocatable :: has_DA                            ! whether has data assimilation

   ! parameters of LETKF
   real(r8), allocatable :: obs_err(:)                       ! observation error
   real(r8), parameter   :: dres = 0.4                       ! search localization radius (deg)
   real(r8), parameter   :: loc_r = 40.0                     ! localization radius (km)
   real(r8), parameter   :: infl = 1.0                       ! inflation factor

   ! data assimilation outputs
   real(r8), allocatable :: trans(:,:)                       ! transformation matrix on each patch
   real(r8), allocatable :: wliq_soi_ens(:,:)                ! soil liquid water content
   real(r8), allocatable :: wliq_soi_ens_da(:,:)             ! soil liquid water content after data assimilation
   real(r8) :: eff_porsl                                     ! effective porosity of each soil layer

   real(r8), allocatable :: pred_obs_p_ens(:,:)              ! predicted observations on each patch
   real(r8), allocatable :: obs_p(:)                         ! observations on each patch
   real(r8), allocatable :: obs_err_p(:)                     ! observation errors on each patch

   real(r8), allocatable :: smap_err(:)                      ! observation errors for SMAP L2 SM

!#############################################################################
! For SMAP L2 soil moisture
!#############################################################################
   ! file path
   character(len=256) :: file_smap                           ! SMAP observation file path
   character(len=256) :: file_grid_smap                      ! SMAP world grid file path

   ! grid
   type(grid_type) :: grid_smap_L2                           ! SMAP L2 EASE 36km grid
   type(spatial_mapping_type) :: mg2p_smap_L2                ! mapping between SMAP L2 grid to patch

   ! time variables used to determine whether has obs
   real(r8), allocatable :: smap_time(:)                     ! seconds of all obs since begin of current day (UTC)
   real(r8), allocatable :: dt_b_smap(:)                     ! delta time between SMAP and begin seconds of current day
   real(r8), allocatable :: dt_e_smap(:)                     ! delta time between SMAP and end seconds of current day

   ! logical variables
   logical :: has_smap_file                                  ! whether has file of SMAP at target hour
   logical :: has_smap_obs                                   ! whether has SMAP obs at current step

   ! O-F climatology
   real(r8), allocatable :: of_clim(:,:)                    ! O-F climatology on EASE grid (lat, lon)
   character(len=256) :: file_of_clim                         ! O-F climatology file path

   ! observations (dimensions changes with time)
   integer :: num_smap_obs                                   ! number of all obs in current file
   integer :: num_smap_obs_domain                            ! number of all obs in simulation domain at current file
   real(r8), allocatable :: smap_lat(:)                      ! latitude of all obs
   real(r8), allocatable :: smap_lon(:)                      ! longitude of all obs
   real(r8), allocatable :: smap_sm(:)                       ! soil moisture of all obs (m3/m3)
   integer,  allocatable :: smap_ii(:)                       ! i-th lat grid in world map of all obs
   integer,  allocatable :: smap_jj(:)                       ! j-th lon grid in world map of all obs

   ! ensemble predicted observations (at patch)
   real(r8), allocatable :: pred_smap_sm_pset_ens(:,:)      ! predicted SM on patch (DEF_DA_ENS_NUM, numpatch)
   real(r8), allocatable :: area_pset(:)                     ! area of each patch across world grid

   ! ensemble predicted observations (at world grid)
   type(block_data_real8_3d) :: pred_smap_sm_wgrid_ens       ! predicted SM on world grid
   type(block_data_real8_2d) :: area_smap_wgrid              ! area of each patch across world grid

   ! ensemble predicted observations (at obs grid)
   real(r8), allocatable :: pred_smap_sm_ogrid_ens(:, :)     ! predicted SM on obs grid
   real(r8) :: area_smap_wgrid_obs                           ! area of each patch across world grid for each obs

   ! observations around patch (dimensions changes with patch)
   integer :: num_smap_p
   logical, allocatable :: index_smap_p(:)                   ! logical index of obs around each patch
   real(r8), allocatable :: smap_lat_p(:)                    ! latitude of obs around each patch
   real(r8), allocatable :: smap_lon_p(:)                    ! longitude of obs around each patch
   real(r8), allocatable :: smap_sm_p(:)                     ! soil moisture of obs around each patch
   real(r8), allocatable :: pred_smap_sm_p_ens(:, :)         ! predicted SM around patch

   ! parameters for distance calculation
   real(r8), allocatable :: d_smap_p(:)                      ! distance between obs and patch center
   real(r8), parameter   :: static_smap_err = 0.04           ! static observation error (m3/m3)

CONTAINS

!-----------------------------------------------------------------------------

   SUBROUTINE init_DA_SM_Retrieval()
      USE MOD_Spmd_Task
      USE MOD_Namelist, only: DEF_DA_obsdir, DEF_domain
      USE MOD_NetCDFSerial
      USE MOD_LandPatch
      USE MOD_Pixelset
      IMPLICIT NONE

! ------------------------ Local Variables ------------------------------------
      character(len=256) :: ip_str, port_str
      integer :: ip_len

!-----------------------------------------------------------------------------

      IF (p_is_master) THEN
         print *, '[MOD_DA_SM_Retrieval] Initializing SMAP L2 soil moisture data assimilation.'
      ENDIF

      ! grid file path of EASE v2.0, 36km world grid for SMAP L2
      file_grid_smap = trim(DEF_DA_obsdir)//'/grid/'//'/SMAP_L2_36km.nc'
      CALL grid_smap_L2%define_from_file(file_grid_smap, 'latitude', 'longitude')

      ! map SMAP L2 grid to patch
      CALL mg2p_smap_L2%build_arealweighted(grid_smap_L2, landpatch)

      IF (p_is_master) THEN
         print *, '[MOD_DA_SM_Retrieval] SMAP L2 grid defined from: ', trim(file_grid_smap)
      ENDIF

   END SUBROUTINE init_DA_SM_Retrieval

!-----------------------------------------------------------------------------

   SUBROUTINE run_DA_SM_Retrieval(idate, deltim)

!-----------------------------------------------------------------------------
      USE MOD_Spmd_task
      USE MOD_TimeManager
      USE MOD_NetCDFBlock
      USE MOD_Mesh
      USE MOD_LandElm
      USE MOD_LandPatch
      USE MOD_Vars_Global
      USE MOD_Vars_1DFluxes
      USE MOD_Vars_1DForcing
      USE MOD_Vars_TimeVariables
      USE MOD_Vars_TimeInvariants
      USE MOD_DA_Vars_TimeVariables
      USE MOD_RangeCheck
      USE MOD_UserDefFun
      USE MOD_DA_EnKF
      USE MOD_Const_Physical, only: denice, denh2o
      IMPLICIT NONE

!------------------------ Dummy Arguments ------------------------------------
      integer, intent(in) :: idate(3)
      real(r8), intent(in) :: deltim

!------------------------ Local Variables ------------------------------------
      real(r8) :: lat_p_n, lat_p_s, lon_p_w, lon_p_e
      real(r8) :: lat_p, lon_p
      integer  :: ib, jb, il, jl, ip, iens, iobs, np, i, n, ndata, isrc, j
      integer  :: sdate(3), smesg(2), rmesg(2)
      integer, allocatable  :: iloc(:)
      integer, allocatable  :: itemp(:)
      real(r8), allocatable :: dtemp(:,:)
      integer  :: iwork, mesg(2)
      real(r8) :: thick1, thick2, sm1, sm2, sm_obs
      integer  :: num_DA_patches

!-----------------------------------------------------------------------------

!#############################################################################
! Identify if there are observations at this time step
!#############################################################################
      ! Initialize DA patch counter
      num_DA_patches = 0

      ! Do not perform DA, only calcuate predict BRT for diagnostic
      IF (DEF_DA_ENS_NUM == 1) THEN
         has_smap_file = .false.
         has_smap_obs = .false.
      ELSE
         ! covert local time to UTC for single point
         sdate = idate
         CALL adj2begin(sdate)
#ifdef SinglePoint
         IF (.not. DEF_simulation_time%greenwich) THEN
            CALL localtime2gmt(sdate)
         ENDIF
#endif
         ! calculate year/month/day/hour of current step
         CALL julian2monthday(sdate(1), sdate(2), month, mday)
         hour = int(sdate(3)/3600)

         ! whether has file at target day
         write (yearstr, '(I4.4)') sdate(1)
         write (monthstr, '(I2.2)') month
         write (daystr, '(I2.2)') mday
         write (hourstr, '(I2.2)') hour

         ! check SMAP L2 soil moisture observations
         file_smap = trim(DEF_DA_obsdir)//'/SMAP_L2_SMP/processed/'//'/SMAP_L2_SM_P_'// &
            trim(yearstr)//'_'//trim(monthstr)//'_'//trim(daystr)//'_'//trim(hourstr)//'.nc'
         inquire (file=trim(file_smap), exist=has_smap_file)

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

            num_smap_obs_domain = count(smap_lat(:) < DEF_domain%edgen .and. smap_lat(:) > DEF_domain%edges .and. &
                     smap_lon(:) > DEF_domain%edgew .and. smap_lon(:) < DEF_domain%edgee)
            IF (num_smap_obs_domain < 50) has_smap_obs = .false.
         ENDIF
      ENDIF

      IF (p_is_master) THEN
         IF (has_smap_obs) THEN
            print *, '[CoLM-DA L2] Have SMAP L2 observations:', trim(file_smap)
         ELSE
            print *, '[CoLM-DA L2] No SMAP L2 observations at this time step.'
         ENDIF
      ENDIF

!#############################################################################
! Read observations
!#############################################################################
      IF (has_smap_obs) THEN
         CALL ncio_read_bcast_serial(file_smap, 'soil_moisture', smap_sm)
         CALL ncio_read_bcast_serial(file_smap, 'ii'           , smap_ii)
         CALL ncio_read_bcast_serial(file_smap, 'jj'           , smap_jj)

         ! subtract O-F climatology if enabled
         IF (DEF_DA_SM_Retrieval_OFC) THEN
            ! idate(2) is day of year
            write(doystr, '(I3.3)') idate(2)
            file_of_clim = trim(DEF_DA_obsdir)//'/SMAP_L2_SMP/of_climatology_daily/'//'SM_O_F_'//trim(doystr)//'_clim.nc'
            CALL ncio_read_bcast_serial(file_of_clim, 'soil_moisture_of', of_clim)
            DO i = 1, num_smap_obs
               IF (.not. isnan(of_clim(smap_jj(i), smap_ii(i)))) THEN
                  smap_sm(i) = smap_sm(i) - of_clim(smap_jj(i), smap_ii(i))
               ENDIF
            ENDDO
         ENDIF
      ENDIF

!#############################################################################
! Calculate predicted observations at observation locations
!#############################################################################
#ifndef SinglePoint
      IF (has_smap_obs) THEN
         ! prepare filter for land patches
         allocate (filter(numpatch))
         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               filter(:) = patchtype <= 2
            ENDIF
         ENDIF

         ! convert model soil moisture (kg/m2) to volumetric water content (m3/m3)
         ! SMAP observation depth is 5cm, use weighted average of first two layers
         IF (p_is_worker) THEN
            IF (numpatch > 0) THEN
               allocate (pred_smap_sm_pset_ens(DEF_DA_ENS_NUM, numpatch))
               DO iens = 1, DEF_DA_ENS_NUM
                  DO np = 1, numpatch
                     IF (patchtype(np) <= 2) THEN
                        pred_smap_sm_pset_ens(iens, np) = (wliq_soisno_ens(1,iens,np) + wliq_soisno_ens(2,iens,np) + &
                              wliq_soisno_ens(3,iens,np)*(0.05-0.0451)/(0.0906-0.0451))/(0.05*denh2o)
                     ELSE
                        pred_smap_sm_pset_ens(iens, np) = spval
                     ENDIF
                  ENDDO
               ENDDO
            ENDIF
         ENDIF

         ! calculate area of each patch across world grid
         IF (p_is_io) CALL allocate_block_data(grid_smap_L2, area_smap_wgrid)
         CALL mg2p_smap_L2%get_sumarea(area_smap_wgrid, filter)

         ! mapping predicted observations from patch to world grid
         IF (p_is_io) THEN
            CALL allocate_block_data(grid_smap_L2, pred_smap_sm_wgrid_ens, DEF_DA_ENS_NUM)
         ENDIF
         CALL mg2p_smap_L2%pset2grid(pred_smap_sm_pset_ens, pred_smap_sm_wgrid_ens, spv=spval, msk=filter)
         deallocate (filter)

         ! crop the predicted observations
         IF (p_is_io) THEN
            allocate (iloc(num_smap_obs))
            allocate (pred_smap_sm_ogrid_ens(num_smap_obs, DEF_DA_ENS_NUM))
            pred_smap_sm_ogrid_ens = -9999.0

            ! crop obs from world grid to all obs grids
            ndata = 0
            DO i = 1, num_smap_obs
               ib = grid_smap_L2%xblk(smap_jj(i))
               jb = grid_smap_L2%yblk(smap_ii(i))
               il = grid_smap_L2%xloc(smap_jj(i))
               jl = grid_smap_L2%yloc(smap_ii(i))
               IF (ib /= 0 .and. jb /= 0) THEN
                  IF (gblock%pio(ib, jb) == p_iam_glb) THEN
                     area_smap_wgrid_obs = area_smap_wgrid%blk(ib, jb)%val(il, jl)
                     IF (area_smap_wgrid_obs /= 0) THEN
#ifdef USEMPI
                        ndata = ndata + 1
                        iloc(ndata) = i
                        pred_smap_sm_ogrid_ens(ndata, :) = (pred_smap_sm_wgrid_ens%blk(ib, jb)%val(:, il, jl))/area_smap_wgrid_obs
#else
                        pred_smap_sm_ogrid_ens(i, :) = (pred_smap_sm_wgrid_ens%blk(ib, jb)%val(:, il, jl))/area_smap_wgrid_obs
#endif
                     ENDIF
                  ENDIF
               ENDIF
            ENDDO

            ! send data from io to masters
#ifdef USEMPI
            smesg = (/p_iam_glb, ndata/)
            CALL mpi_send(smesg, 2, MPI_INTEGER, p_address_master, mpi_tag_mesg, p_comm_glb, p_err)

            IF (ndata > 0) THEN
               CALL mpi_send(iloc(1:ndata), ndata, MPI_INTEGER, p_address_master, mpi_tag_data, p_comm_glb, p_err)

               allocate (dtemp(ndata, DEF_DA_ENS_NUM))
               dtemp = pred_smap_sm_ogrid_ens(1:ndata, :)
               CALL mpi_send(dtemp, ndata*DEF_DA_ENS_NUM, MPI_DOUBLE, p_address_master, mpi_tag_data, p_comm_glb, p_err)
               deallocate (dtemp)
            ENDIF
#endif
            deallocate (iloc)
            deallocate (pred_smap_sm_wgrid_ens%blk)
         ENDIF

         ! broadcast from master to all workers
#ifdef USEMPI
         IF (p_is_master) THEN
            allocate (pred_smap_sm_ogrid_ens(num_smap_obs, DEF_DA_ENS_NUM))
            pred_smap_sm_ogrid_ens = -9999.0
            DO ip = 0, p_np_io - 1
               CALL mpi_recv(rmesg, 2, MPI_INTEGER, MPI_ANY_SOURCE, mpi_tag_mesg, p_comm_glb, p_stat, p_err)

               ndata = rmesg(2)
               IF (ndata > 0) THEN
                  allocate (itemp(ndata))
                  allocate (dtemp(ndata, DEF_DA_ENS_NUM))

                  isrc = rmesg(1)
                  CALL mpi_recv(itemp, ndata, MPI_INTEGER, isrc, mpi_tag_data, p_comm_glb, p_stat, p_err)
                  CALL mpi_recv(dtemp, ndata*DEF_DA_ENS_NUM, MPI_DOUBLE, isrc, mpi_tag_data, p_comm_glb, p_stat, p_err)
                  pred_smap_sm_ogrid_ens(itemp, :) = dtemp

                  deallocate (itemp)
                  deallocate (dtemp)
               ENDIF
            ENDDO
         ENDIF

         IF (.not. allocated(pred_smap_sm_ogrid_ens)) THEN
            allocate (pred_smap_sm_ogrid_ens(num_smap_obs, DEF_DA_ENS_NUM))
         ENDIF
         CALL mpi_bcast(pred_smap_sm_ogrid_ens, num_smap_obs*DEF_DA_ENS_NUM, MPI_DOUBLE, p_address_master, p_comm_glb, p_err)
#endif
      ENDIF
#endif

!#############################################################################
! Run data assimilation
!#############################################################################
      has_DA = .false.
      IF (has_smap_obs) THEN
         ! for grid data assimilation
         IF (p_is_worker) THEN
            DO np = 1, numpatch

!#############################################################################
! 1. Find observations around each patch
!#############################################################################
               ! regions info around target patch
               lat_p_n = patchlatr(np)*180/pi + dres
               lat_p_s = patchlatr(np)*180/pi - dres
               lon_p_w = patchlonr(np)*180/pi - dres
               lon_p_e = patchlonr(np)*180/pi + dres

               ! find observations around each patch
               num_obs_p = 0
               num_smap_p = 0
               IF (has_smap_obs) THEN
                  num_smap_p = count(smap_lat(:) < lat_p_n .and. smap_lat(:) > lat_p_s .and. &
                        smap_lon(:) > lon_p_w .and. smap_lon(:) < lon_p_e .and. &
                        smap_time(:) - idate_b >= 0 .and. smap_time(:) - idate_e <= 0 .and. &
                        smap_sm(:) < 2.0 .and. smap_sm(:) > -2.0 .and. pred_smap_sm_ogrid_ens(:,1) > 0)
               ENDIF
               num_obs_p = num_smap_p

!#############################################################################
! 2. Perform data assimilation
!#############################################################################
               IF (num_obs_p > 0) THEN
                  ! allocate memory for data assimilation
                  allocate (trans          (DEF_DA_ENS_NUM,DEF_DA_ENS_NUM))
                  allocate (wliq_soi_ens   (nl_soil,   DEF_DA_ENS_NUM    ))
                  allocate (wliq_soi_ens_da(nl_soil,   DEF_DA_ENS_NUM    ))
                  allocate (obs_err        (num_obs_p                    ))
                  allocate (pred_obs_p_ens (num_obs_p, DEF_DA_ENS_NUM    ))
                  allocate (obs_p          (num_obs_p                    ))

!#############################################################################
! 2.1. Prepare observations around target patch
!#############################################################################
                  IF (num_smap_p > 0) THEN
                     IF (allocated(index_smap_p      )) deallocate (index_smap_p      )
                     IF (allocated(smap_lat_p        )) deallocate (smap_lat_p        )
                     IF (allocated(smap_lon_p        )) deallocate (smap_lon_p        )
                     IF (allocated(smap_sm_p         )) deallocate (smap_sm_p         )
                     IF (allocated(pred_smap_sm_p_ens)) deallocate (pred_smap_sm_p_ens)
                     IF (allocated(smap_err          )) deallocate (smap_err          )
                     IF (allocated(d_smap_p          )) deallocate (d_smap_p          )

                     allocate (index_smap_p(num_smap_obs                    ))
                     allocate (smap_lat_p  (num_smap_p                      ))
                     allocate (smap_lon_p  (num_smap_p                      ))
                     allocate (smap_sm_p   (num_smap_p                      ))
                     allocate (pred_smap_sm_p_ens(num_smap_p, DEF_DA_ENS_NUM))
                     allocate (smap_err    (num_smap_p                      ))
                     allocate (d_smap_p    (num_smap_p                      ))

                     ! logical index of observations around this patch
                     index_smap_p = (smap_lat(:) < lat_p_n .and. smap_lat(:) > lat_p_s .and. &
                           smap_lon(:) > lon_p_w .and. smap_lon(:) < lon_p_e .and. &
                           smap_time(:) - idate_b >= 0 .and. smap_time(:) - idate_e <= 0 .and. &
                           smap_sm(:) < 2.0 .and. smap_sm(:) > -2.0 .and. pred_smap_sm_ogrid_ens(:,1) > 0)

                     ! pack observations around target patch
                     smap_lat_p = pack(smap_lat, index_smap_p)
                     smap_lon_p = pack(smap_lon, index_smap_p)
                     smap_sm_p  = pack(smap_sm,  index_smap_p)
                     DO iens = 1, DEF_DA_ENS_NUM
                        pred_smap_sm_p_ens(:, iens) = pack(pred_smap_sm_ogrid_ens(:, iens), index_smap_p)
                     ENDDO

                     ! distance between obs and patch center (Haversine formula)
                     d_smap_p = 2*6.3781e3*asin(sqrt(sin((smap_lat_p*pi/180 - patchlatr(np))/2.0)**2 + &
                        cos(smap_lat_p*pi/180)*cos(patchlatr(np))*sin((smap_lon_p*pi/180 - patchlonr(np))/2.0)**2))

                     ! calculate weighted observation error using Gaussian localization
                     smap_err = static_smap_err**2/(exp((-d_smap_p**2)/(2*loc_r**2)))
                  ENDIF

!#############################################################################
! 2.2. Set observation error and predicted observations
!#############################################################################
                  ! SMAP L2 soil moisture
                  IF (num_smap_p > 0) THEN
                     obs_p(1:num_smap_p)             = smap_sm_p(1:num_smap_p)
                     obs_err(1:num_smap_p)           = smap_err (1:num_smap_p)
                     pred_obs_p_ens(1:num_smap_p, :) = pred_smap_sm_p_ens(1:num_smap_p, :)
                  ENDIF

!#############################################################################
! 2.3. Perform LETKF
!#############################################################################
                  CALL letkf(DEF_DA_ENS_NUM, num_obs_p, &
                       pred_obs_p_ens, obs_p, obs_err, infl, &
                       trans)

!#############################################################################
! 2.5. Calculate analysis value
!#############################################################################
                  IF (patchtype(np) < 3) THEN ! ocean, lake, ice
                     has_DA = .true.
                     num_DA_patches = num_DA_patches + 1

                     ! soil layer
                     DO iens = 1, DEF_DA_ENS_NUM
                        wliq_soi_ens(:, iens) = wliq_soisno_ens(1:, iens, np)
                     ENDDO

                     ! analysis
                     CALL dgemm('N', 'N', nl_soil, DEF_DA_ENS_NUM, DEF_DA_ENS_NUM, 1.0_8, wliq_soi_ens, &
                           nl_soil, trans, DEF_DA_ENS_NUM, 0.0_8, wliq_soi_ens_da, nl_soil)

                     ! save analysis results
                     wliq_soi_ens_da = max(0.0, wliq_soi_ens_da)
                     DO iens = 1, DEF_DA_ENS_NUM
                        wliq_soisno_ens(1:2, iens, np) = wliq_soi_ens_da(1:2, iens)
                     ENDDO

                     ! limit the soil liquid and ice water in a reasonable range
                     DO i = 1, nl_soil
                        DO iens = 1, DEF_DA_ENS_NUM
                           ! lower bound
                           wliq_soisno_ens(i, iens, np) = max(0.0d0, wliq_soisno_ens(i, iens, np))
                           wice_soisno_ens(i, iens, np) = max(0.0d0, wice_soisno_ens(i, iens, np))
                           IF (wliq_soisno_ens(i, iens, np) == 0.0 .and. wice_soisno_ens(i, iens, np) == 0.0) THEN
                              IF (t_soisno_ens(i, iens, np) - tfrz < -5.0) THEN
                                 wice_soisno_ens(i, iens, np) = 1e-10
                              ELSE
                                 wliq_soisno_ens(i, iens, np) = 1e-10
                              ENDIF
                           ENDIF

                           ! upper bound
                           wliq_soisno_ens(i, iens, np) = min(porsl(i, np)*(dz_soi(i)*denh2o), wliq_soisno_ens(i, iens, np))
                           eff_porsl = max(0.0d0, porsl(i, np) - wliq_soisno_ens(i, iens, np)/(dz_soi(i)*denh2o))
                           wice_soisno_ens(i, iens, np) = min(eff_porsl*(dz_soi(i)*denice), wice_soisno_ens(i, iens, np))
                        ENDDO
                     ENDDO

                     ! move residual water to water table
                     wa_ens(:, np) = wa_ens(:, np) - sum(wliq_soisno_ens(1:, :, np) - wliq_soi_ens, dim=1)

                     ! update volumetric water content for diagnostic
                     DO iens = 1, DEF_DA_ENS_NUM
                        h2osoi_ens(:, iens, np) = wliq_soisno_ens(1:, iens, np)/(dz_soi(:)*denh2o) + wice_soisno_ens(1:, iens, np)/(dz_soi(:)*denice)
                        h2osoi_ens(:, iens, np) = min(1.0d0, h2osoi_ens(:, iens, np))
                        h2osoi_ens(:, iens, np) = max(0.0d0, h2osoi_ens(:, iens, np))
                     ENDDO

                     ! !===================================================
                     ! ! DEBUG begin: Print before/after DA comparison for first few patches
                     ! !===================================================
                     ! IF (np <= 5) THEN
                     !    WRITE(*,'(A,I6,A,I6)') '[DEBUG DA] np=',np,' p_iam_glb=',p_iam_glb
                     !    WRITE(*,'(A,F10.4,A,F10.4)') 'lat=',patchlatr(np)*180/pi,' lon=',patchlonr(np)*180/pi
                     !    WRITE(*,'(A,I3,A,I3)') 'num_obs_p=',num_obs_p,' num_smap_p=',num_smap_p
                     !    WRITE(*,'(A,I6,A,I6,A,*(F10.6))') 'np=',np,' p_iam_glb=',p_iam_glb,' obs:', (obs_p(i),i=1,num_obs_p)
                     !    WRITE(*,'(A,I6,A,I6,A,*(F10.6))') 'np=',np,' p_iam_glb=',p_iam_glb,' B:', (sum(pred_obs_p_ens(i,:))/DEF_DA_ENS_NUM,i=1,num_obs_p)
                     !    WRITE(*,'(A,I6,A,I6,A,*(F10.6))') 'np=',np,' p_iam_glb=',p_iam_glb,' O-B:', (obs_p(i)-sum(pred_obs_p_ens(i,:))/DEF_DA_ENS_NUM,i=1,num_obs_p)
                     !    WRITE(*,'(A,I6,A,I6,A,F10.6)') 'np=',np,' p_iam_glb=',p_iam_glb,' SM_before:', wliq_h2osoi_5cm_b(np)
                     !    WRITE(*,'(A,I6,A,I6,A,F10.6)') 'np=',np,' p_iam_glb=',p_iam_glb,' SM_after:', &
                     !         (sum(wliq_soisno_ens(1,:,np))+sum(wliq_soisno_ens(2,:,np))+ &
                     !          sum(wliq_soisno_ens(3,:,np))*(0.05-0.0451)/(0.0906-0.0451))/ &
                     !          (0.05*denh2o*DEF_DA_ENS_NUM)
                     !    WRITE(*,'(A,I6,A,I6,A,F10.6)') 'np=',np,' p_iam_glb=',p_iam_glb,' A-B:', &
                     !         ((sum(wliq_soisno_ens(1,:,np))+sum(wliq_soisno_ens(2,:,np))+ &
                     !          sum(wliq_soisno_ens(3,:,np))*(0.05-0.0451)/(0.0906-0.0451))/ &
                     !          (0.05*denh2o*DEF_DA_ENS_NUM)) - wliq_h2osoi_5cm_b(np)
                     !    WRITE(*,'(A,I6,A,I6,A,*(F10.6))') 'np=',np,' p_iam_glb=',p_iam_glb,' O-A:', &
                     !         (obs_p(i)-((sum(wliq_soisno_ens(1,:,np))+sum(wliq_soisno_ens(2,:,np))+ &
                     !          sum(wliq_soisno_ens(3,:,np))*(0.05-0.0451)/(0.0906-0.0451))/ &
                     !          (0.05*denh2o*DEF_DA_ENS_NUM)),i=1,num_obs_p)
                     ! ENDIF
                     ! !===================================================
                     ! ! DEBUG end: Print before/after DA comparison for first few patches
                     ! !===================================================
                  ENDIF
               ENDIF

!#############################################################################
! deallocate memory changes with patch
!#############################################################################
               IF (allocated(trans                )) deallocate (trans                )
               IF (allocated(smap_err             )) deallocate (smap_err             )
               IF (allocated(d_smap_p             )) deallocate (d_smap_p             )
               IF (allocated(pred_obs_p_ens       )) deallocate (pred_obs_p_ens       )
               IF (allocated(obs_p                )) deallocate (obs_p                )
               IF (allocated(obs_err              )) deallocate (obs_err              )
               IF (allocated(wliq_soi_ens         )) deallocate (wliq_soi_ens         )
               IF (allocated(wliq_soi_ens_da      )) deallocate (wliq_soi_ens_da      )

               IF (allocated(index_smap_p         )) deallocate (index_smap_p         )
               IF (allocated(smap_lat_p           )) deallocate (smap_lat_p           )
               IF (allocated(smap_lon_p           )) deallocate (smap_lon_p           )
               IF (allocated(smap_sm_p            )) deallocate (smap_sm_p            )
               IF (allocated(pred_smap_sm_p_ens   )) deallocate (pred_smap_sm_p_ens   )
            ENDDO
         ENDIF
      ENDIF

!#############################################################################
! deallocate memory changes with time
!#############################################################################
      IF (allocated(smap_time)) deallocate(smap_time)
      IF (allocated(smap_lat )) deallocate(smap_lat )
      IF (allocated(smap_lon )) deallocate(smap_lon )
      IF (allocated(smap_sm  )) deallocate(smap_sm  )
      IF (allocated(smap_ii  )) deallocate(smap_ii  )
      IF (allocated(smap_jj  )) deallocate(smap_jj  )

      IF (allocated(pred_smap_sm_pset_ens )) deallocate (pred_smap_sm_pset_ens )
      IF (allocated(pred_smap_sm_ogrid_ens)) deallocate (pred_smap_sm_ogrid_ens)

   END SUBROUTINE run_DA_SM_Retrieval

!-----------------------------------------------------------------------------

   SUBROUTINE end_DA_SM_Retrieval()

!-----------------------------------------------------------------------------
      IMPLICIT NONE

!-----------------------------------------------------------------------------

      IF (p_is_master) THEN
         print *, '[MOD_DA_SM_Retrieval] Ending SMAP L2 soil moisture data assimilation.'
      ENDIF

      IF (allocated(of_clim)) deallocate(of_clim)

   END SUBROUTINE end_DA_SM_Retrieval

!-----------------------------------------------------------------------------

END MODULE MOD_DA_SM_Retrieval
! #endif
