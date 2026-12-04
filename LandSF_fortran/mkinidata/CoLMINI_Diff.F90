#include <define.h>
! #ifdef DataAssimilation
PROGRAM CoLMINI_Diff

!=======================================================================
!  Initialization of Land Characteristic Parameters and Initial State
!  Variables with soil moisture diffusion model ensemble sample
!
!  This program reads an existing restart file and an ensemble sample file
!  (soil moisture from top two layers on grid), maps the grid data to patch,
!  replaces the top two soil layers with the ensemble sample values,
!  adjusts groundwater (wa_ens) to conserve water mass, and writes the
!  modified initial state back to the restart file.
!
!=======================================================================

   USE MOD_Precision
   USE IEEE_ARITHMETIC
   USE MOD_Namelist
   USE MOD_SPMD_Task
   USE MOD_Block
   USE MOD_Pixel
   USE MOD_Mesh
   USE MOD_LandElm
   USE MOD_NetCDFVector
#ifdef CATCHMENT
   USE MOD_LandHRU
#endif
   USE MOD_LandPatch
   USE MOD_SrfdataRestart
   USE MOD_Vars_Global
   USE MOD_Const_LC
   USE MOD_Const_PFT
   USE MOD_Const_Physical, only: denh2o
   USE MOD_TimeManager

   ! DA related modules
   USE MOD_DA_Vars_TimeVariables

   ! Spatial mapping - use existing from MOD_DA_SM_Diff
   USE MOD_SpatialMapping
   USE MOD_NetCDFBlock
   USE MOD_DataType
   USE MOD_Hist, only: hist_init
   USE MOD_HistGridded, only: ghist, mp2g_hist
   USE MOD_DA_SM_Diff, only: ghist_diff, mp2g_diff, init_diff_map
   USE MOD_DA_SM_Diff, only: ncio_read_block_real8_4d_time_diff

#if (defined LULC_IGBP_PFT || defined LULC_IGBP_PC)
   USE MOD_LandPFT
#endif
#ifdef URBAN_MODEL
   USE MOD_LandUrban
#endif
#ifdef SinglePoint
   USE MOD_SingleSrfdata
#endif
#if (defined UNSTRUCTURED || defined CATCHMENT)
   USE MOD_ElmVector
#endif
#ifdef CATCHMENT
   USE MOD_HRUVector
#endif

   IMPLICIT NONE

!-------------------------- Local Variables ----------------------------
   character(len=256) :: nlfile
   character(len=256) :: casename
   character(len=256) :: dir_landdata
   character(len=256) :: dir_restart
   character(len=256) :: dir_hist
   character(len=256) :: fsrfdata

   ! Date variables
   integer  :: s_year
   integer  :: s_month
   integer  :: s_day
   integer  :: s_julian
   integer  :: s_seconds
   integer  :: idate(3)
   integer  :: lc_year
   logical  :: greenwich

   ! Sample file path
   character(len=256) :: file_sample

   ! Grid and mapping - use from MOD_DA_SM_Diff
   ! (ghist_diff and mp2g_diff are used directly)

   ! Soil moisture sample data on grid
   type(block_data_real8_4d) :: wliq_soi_ens_grid

   ! Local arrays for soil moisture
   real(r8), allocatable :: wliq_soi_ens(:,:,:)  ! soil liquid water on patch (kg/m2), dim: (soilsnow, nens, npatch)

   ! For water balance adjustment
   real(r8), allocatable :: wliq_top2_old(:,:)  ! old top 2 layers water (kg/m2), dim: (nens, npatch)
   real(r8), allocatable :: wliq_top2_new(:,:)  ! new top 2 layers water (kg/m2), dim: (nens, npatch)
   real(r8) :: dwliq

   ! Indices
   integer :: ipatch, iens

   ! Compress flag for output
   integer :: compress

   ! File name components
   character(len=14)  :: cdate
   character(len=256) :: cyear
   character(len=256) :: file_restart

   integer*8 :: start_time, end_time, c_per_sec, time_used

#ifdef USEMPI
   CALL spmd_init()
#endif

   IF (p_is_master) THEN
      CALL system_clock(start_time)
   ENDIF

   ! ----------------------------------------------------------------------
   ! Read namelist
   CALL getarg(1, nlfile)
   CALL read_namelist(nlfile)

   casename     = DEF_CASE_NAME
   dir_landdata = DEF_dir_landdata
   dir_hist     = DEF_dir_history
   dir_restart  = DEF_dir_restart
   greenwich    = DEF_simulation_time%greenwich
   s_year       = DEF_simulation_time%start_year
   s_month      = DEF_simulation_time%start_month
   s_day        = DEF_simulation_time%start_day
   s_seconds    = DEF_simulation_time%start_sec

   ! Set compress level from namelist
   compress = DEF_REST_CompressLevel

#ifdef SinglePoint
   fsrfdata = trim(dir_landdata) // '/srfdata.nc'
#ifndef URBAN_MODEL
   CALL read_surface_data_single(fsrfdata, mksrfdata=.false.)
#else
   CALL read_urban_surface_data_single(fsrfdata, mksrfdata=.false., mkrun=.true.)
#endif
#endif

   ! Convert date
   CALL monthday2julian(s_year, s_month, s_day, s_julian)
   idate(1) = s_year; idate(2) = s_julian; idate(3) = s_seconds
   CALL adj2begin(idate)

#ifdef LULCC
   lc_year = idate(1)
   DEF_LC_YEAR = lc_year
#else
   lc_year = DEF_LC_YEAR
#endif

   ! Initialize global variables
   CALL Init_GlobalVars
   CALL Init_LC_Const
   CALL Init_PFT_Const

#ifndef SinglePoint

   ! Load land data
   CALL pixel%load_from_file(dir_landdata)
   CALL gblock%load_from_file(dir_landdata)
   CALL mesh_load_from_file(dir_landdata, lc_year)

   CALL pixelset_load_from_file(dir_landdata, 'landelm', landelm, numelm, lc_year)

#ifdef CATCHMENT
   CALL pixelset_load_from_file(dir_landdata, 'landhru', landhru, numhru, lc_year)
#endif

   CALL pixelset_load_from_file(dir_landdata, 'landpatch', landpatch, numpatch, lc_year)

#if (defined LULC_IGBP_PFT || defined LULC_IGBP_PC)
   CALL pixelset_load_from_file(dir_landdata, 'landpft', landpft, numpft, lc_year)
   CALL map_patch_to_pft
#endif

#ifdef URBAN_MODEL
   CALL pixelset_load_from_file(dir_landdata, 'landurban', landurban, numurban, lc_year)
   CALL map_patch_to_urban
#endif

#if (defined UNSTRUCTURED || defined CATCHMENT)
   CALL elm_vector_init()
#ifdef CATCHMENT
   CALL hru_vector_init()
#endif
#endif

#endif

   ! Initialize DA variables (ensemble related)
   CALL allocate_DATimeVariables()
   CALL mpi_barrier(p_comm_glb, p_err)

   ! ----------------------------------------------------------------------
   ! Create grid for the ensemble sample file (using default 0.5 degree resolution)
   ! The grid will be defined based on the domain from the sample file
   ! ----------------------------------------------------------------------

   ! Allocate arrays on worker processes with valid patches only
   IF (p_is_worker .AND. numpatch > 0) THEN
      ! Allocate for patch data: (soilsnow, ens, patch)
      allocate(wliq_soi_ens(2, DEF_DA_ENS_NUM, numpatch))
      allocate(wliq_top2_old(DEF_DA_ENS_NUM, numpatch))
      allocate(wliq_top2_new(DEF_DA_ENS_NUM, numpatch))
   ENDIF

   ! ----------------------------------------------------------------------
   ! Read existing restart file to get wliq_soisno_ens and wa_ens
   ! ----------------------------------------------------------------------
   write(cyear, '(i4.4)') lc_year
   write(cdate, '(i4.4,"-",i3.3,"-",i5.5)') idate(1), idate(2), idate(3)

   ! Construct filename with ensemble and snow layer suffix for reading
   ! The actual files have suffix like _e100_n05, _e100_n10, etc.
   file_restart = trim(dir_restart)//'/'//trim(cdate)//'/'//trim(casename)//'_restart_DA_'//trim(cdate)//'_lc'//trim(cyear)//'.nc'

   IF (p_is_master) THEN
      write(*,*) 'Reading restart file: ', trim(file_restart)
   ENDIF

   ! Read wliq_soisno_ens and wa_ens from restart file
   CALL READ_DATimeVariables(idate, lc_year, casename, dir_restart)

   ! Save old top 2 layers water content (on worker only with valid patches)
   IF (p_is_worker .AND. numpatch > 0) THEN
      DO iens = 1, DEF_DA_ENS_NUM
         DO ipatch = 1, numpatch
            wliq_top2_old(iens, ipatch) = wliq_soisno_ens(1, iens, ipatch) + wliq_soisno_ens(2, iens, ipatch)
         ENDDO
      ENDDO
   ENDIF

   IF (p_is_master) THEN
      write(*,*) 'Successfully read wliq_soisno_ens and wa_ens from restart file'
   ENDIF

   ! ----------------------------------------------------------------------
   ! Read ensemble sample file (grid data) - first get grid info from the file
   ! ----------------------------------------------------------------------
   file_sample = trim(dir_restart) // '/' // trim(casename) // '_ens_diff_sample.nc'

   IF (p_is_master) THEN
      write(*,*) 'Reading ensemble sample file: ', trim(file_sample)
      write(*,*) 'Initializing grid and spatial mapping...'
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   CALL hist_init(dir_hist)
   CALL init_diff_map()
   CALL mpi_barrier(p_comm_glb, p_err)

   IF (p_is_master) THEN
      write(*,*) 'Building spatial mapping from patch to grid...'
   ENDIF

   ! Allocate grid data for top 2 soil layers
   ! Note: sample file has dimensions (sample=100, soilsnow=2, lat=128, lon=128)
   IF (p_is_io) THEN
      CALL allocate_block_data(ghist_diff, wliq_soi_ens_grid, 2, DEF_DA_ENS_NUM)
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   ! Read sample data from grid file
   ! The variable name in sample file is 'wliq_soisno'
   ! Note: file has dimensions (sample=100, soilsnow=2, lat=128, lon=128)
   CALL ncio_read_block_real8_4d_time_diff(file_sample, 'wliq_soisno', ghist_diff, 2, DEF_DA_ENS_NUM, 1, wliq_soi_ens_grid)

   IF (p_is_master) THEN
      write(*,*) 'Successfully read ensemble sample data from grid file'
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   ! ----------------------------------------------------------------------
   ! Map grid data to patch using area-weighted mapping
   ! ----------------------------------------------------------------------
   CALL mp2g_diff%grid2pset(wliq_soi_ens_grid, 2, DEF_DA_ENS_NUM, wliq_soi_ens)

   IF (p_is_master) THEN
      write(*,*) 'Successfully mapped grid data to patch'
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   ! ----------------------------------------------------------------------
   ! Replace top 2 soil layers with ensemble sample values
   ! and adjust groundwater to conserve water mass (on worker with valid patches only)
   ! ----------------------------------------------------------------------
   IF (p_is_worker .AND. numpatch > 0) THEN
      ! Convert from volumetric soil moisture (m3/m3) to mass (kg/m2)
      ! and adjust groundwater to conserve water
      DO iens = 1, DEF_DA_ENS_NUM
         DO ipatch = 1, numpatch
            ! Skip invalid data or invalid (NaN in sample file, spval = -1e36)
            IF (IEEE_IS_NAN(wliq_soi_ens(1, iens, ipatch))) CYCLE
            IF (IEEE_IS_NAN(wliq_soi_ens(2, iens, ipatch))) CYCLE
            IF (wliq_top2_old(iens, ipatch) < -1e30) CYCLE
            IF (wa_ens       (iens, ipatch) < -1e30) CYCLE

            ! Convert layer 1/2: volumetric (m3/m3) -> mass (kg/m2)
            wliq_soi_ens(1, iens, ipatch) = wliq_soi_ens(1, iens, ipatch) * denh2o * dz_soi(1)
            wliq_soi_ens(2, iens, ipatch) = wliq_soi_ens(2, iens, ipatch) * denh2o * dz_soi(2)

            ! Calculate water difference in top 2 layers
            wliq_top2_new(iens, ipatch) = wliq_soi_ens(1, iens, ipatch) + wliq_soi_ens(2, iens, ipatch)

            ! Calculate water change
            dwliq = wliq_top2_new(iens, ipatch) - wliq_top2_old(iens, ipatch)

            ! Adjust groundwater (wa_ens) to conserve water
            ! If soil water increases, groundwater decreases, and vice versa
            wa_ens(iens, ipatch) = wa_ens(iens, ipatch) - dwliq
         ENDDO
      ENDDO

      ! Replace top 2 layers with new values
      wliq_soisno_ens(1:2, :, :) = wliq_soi_ens
   ENDIF

   IF (p_is_master) THEN
      write(*,*) 'Successfully replaced top 2 soil layers and adjusted groundwater'
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   ! ----------------------------------------------------------------------
   ! Write modified data back to restart file
   ! Write only the two modified variables using direct ncio_write_vector
   ! ----------------------------------------------------------------------
   file_restart = trim(dir_restart)//'/'//trim(cdate)//'/'//trim(casename)//'_restart_DA_'//trim(cdate)//'_lc'//trim(cyear)//'.nc'

   IF (p_is_master) THEN
      write(*,*) 'Writing modified restart file: ', trim(file_restart)
   ENDIF
   CALL mpi_barrier(p_comm_glb, p_err)

   CALL WRITE_DATimeVariables(idate, lc_year, casename, dir_restart)

   IF (p_is_master) THEN
      write(*,*) 'Successfully wrote modified restart file'
      write(*,*) 'CoLMINI_Diff Execution Completed'
   ENDIF

   ! ----------------------------------------------------------------------
   ! Cleanup (on worker with valid patches only)
   ! ----------------------------------------------------------------------
   IF (p_is_worker .AND. numpatch > 0) THEN
      deallocate(wliq_soi_ens)
      deallocate(wliq_top2_old)
      deallocate(wliq_top2_new)
   ENDIF
   CALL block_data_real8_4d_free_mem(wliq_soi_ens_grid)

#ifdef USEMPI
   CALL mpi_barrier(p_comm_glb, p_err)
#endif

   IF (p_is_master) THEN
      CALL system_clock(end_time, count_rate=c_per_sec)
      time_used = (end_time - start_time) / c_per_sec
      IF (time_used >= 3600) THEN
         write(*,101) time_used/3600, mod(time_used,3600)/60, mod(time_used,60)
         101 format (/,'Overall system time used:', I4, ' hours', I3, ' minutes', I3, ' seconds.')
      ELSEIF (time_used >= 60) THEN
         write(*,102) time_used/60, mod(time_used,60)
         102 format (/,'Overall system time used:', I3, ' minutes', I3, ' seconds.')
      ELSE
         write(*,103) time_used
         103 format (/,'Overall system time used:', I3, ' seconds.')
      ENDIF
   ENDIF

#ifdef USEMPI
   CALL spmd_exit
#endif

END PROGRAM CoLMINI_Diff
! ----------------------------------------------------------------------
! #endif
! EOP