#include <define.h>

MODULE MOD_GridConcat

#ifdef USEMPI

    USE MOD_Precision
    USE MOD_Grid, only: grid_concat_type
    USE MOD_DataType, only: block_data_real8_2d, block_data_real8_3d, block_data_real8_4d
    USE MOD_Block, only: gblock
    IMPLICIT NONE

    INTERFACE gather_concat
        MODULE PROCEDURE gather_concat_2d
        MODULE PROCEDURE gather_concat_3d
        MODULE PROCEDURE gather_concat_4d
    END INTERFACE gather_concat

    INTERFACE scatter_concat
        MODULE PROCEDURE scatter_concat_2d
        MODULE PROCEDURE scatter_concat_3d
        MODULE PROCEDURE scatter_concat_4d
    END INTERFACE scatter_concat

CONTAINS

   SUBROUTINE gather_concat_2d(grid_concat, block_data, mdata)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      type(block_data_real8_2d), intent(in) :: block_data
      real(r8), intent(inout) :: mdata(:,:)

      integer :: iblk, jblk, ixseg, iyseg, idata
      integer :: xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(3), smesg(3), isrc
      real(r8), allocatable :: sbuf(:,:), rbuf(:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  allocate(sbuf(xcnt, ycnt))
                  sbuf = block_data%blk(iblk, jblk)%val(xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt)
                  smesg = (/p_iam_glb, ixseg, iyseg/)
                  CALL mpi_send(smesg, 3, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  CALL mpi_send(sbuf, xcnt*ycnt, MPI_DOUBLE, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  deallocate(sbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 3, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(rbuf(xcnt, ycnt))
            CALL mpi_recv(rbuf, xcnt*ycnt, MPI_DOUBLE, &
                          isrc, mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt) = rbuf
            deallocate(rbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE gather_concat_2d

!-----------------------------------------------------------------------------

   SUBROUTINE gather_concat_3d(grid_concat, block_data, mdata)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      type(block_data_real8_3d), intent(in) :: block_data
      real(r8), intent(inout) :: mdata(:,:,:)

      integer :: iblk, jblk, ixseg, iyseg, idata, idim1
      integer :: ndim1, xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(4), smesg(4), isrc
      real(r8), allocatable :: sbuf(:,:,:), rbuf(:,:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  ndim1 = size(block_data%blk(iblk, jblk)%val, 1)
                  allocate(sbuf(ndim1, xcnt, ycnt))
                  sbuf = block_data%blk(iblk, jblk)%val(:, xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt)
                  smesg = (/p_iam_glb, ixseg, iyseg, ndim1/)
                  CALL mpi_send(smesg, 4, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  CALL mpi_send(sbuf, ndim1*xcnt*ycnt, MPI_DOUBLE, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  deallocate(sbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 4, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            ndim1 = rmesg(4)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(rbuf(ndim1, xcnt, ycnt))
            CALL mpi_recv(rbuf, ndim1*xcnt*ycnt, MPI_DOUBLE, &
                          isrc, mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            DO idim1 = 1, ndim1
               mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt, idim1) = rbuf(idim1,:,:)
            ENDDO
            deallocate(rbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE gather_concat_3d

!-----------------------------------------------------------------------------

   SUBROUTINE gather_concat_4d(grid_concat, block_data, mdata)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      type(block_data_real8_4d), intent(in) :: block_data
      real(r8), intent(inout) :: mdata(:,:,:,:)

      integer :: iblk, jblk, ixseg, iyseg, idata, idim1, idim2
      integer :: ndim1, ndim2, xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(5), smesg(5), isrc
      real(r8), allocatable :: sbuf(:,:,:,:), rbuf(:,:,:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  ndim1 = size(block_data%blk(iblk, jblk)%val, 1)
                  ndim2 = size(block_data%blk(iblk, jblk)%val, 2)
                  allocate(sbuf(ndim1, ndim2, xcnt, ycnt))
                  sbuf = block_data%blk(iblk, jblk)%val(:, :, xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt)
                  smesg = (/p_iam_glb, ixseg, iyseg, ndim1, ndim2/)
                  CALL mpi_send(smesg, 5, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  CALL mpi_send(sbuf, ndim1*ndim2*xcnt*ycnt, MPI_DOUBLE, p_address_master, &
                                mpi_tag_mesg+0, p_comm_glb, p_err)
                  deallocate(sbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 5, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            ndim1 = rmesg(4)
            ndim2 = rmesg(5)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(rbuf(ndim1, ndim2, xcnt, ycnt))
            CALL mpi_recv(rbuf, ndim1*ndim2*xcnt*ycnt, MPI_DOUBLE, &
                          isrc, mpi_tag_mesg+0, p_comm_glb, p_stat, p_err)
            DO idim2 = 1, ndim2
               DO idim1 = 1, ndim1
                  mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt, idim1, idim2) = rbuf(idim1,idim2,:,:)
               ENDDO
            ENDDO
            deallocate(rbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE gather_concat_4d

!-----------------------------------------------------------------------------

   SUBROUTINE scatter_concat_2d(grid_concat, mdata, block_data)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      real(r8), intent(in) :: mdata(:,:)
      type(block_data_real8_2d), intent(inout) :: block_data

      integer :: iblk, jblk, ixseg, iyseg, idata
      integer :: xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(3), smesg(3), isrc
      real(r8), allocatable :: sbuf(:,:), rbuf(:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  smesg = (/p_iam_glb, ixseg, iyseg/)
                  CALL mpi_send(smesg, 3, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+1, p_comm_glb, p_err)
                  allocate(rbuf(xcnt, ycnt))
                  CALL mpi_recv(rbuf, xcnt*ycnt, MPI_DOUBLE, &
                                p_address_master, mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
                  block_data%blk(iblk, jblk)%val(xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt) = rbuf
                  deallocate(rbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 3, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(sbuf(xcnt, ycnt))
            sbuf = mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt)
            CALL mpi_send(sbuf, xcnt*ycnt, MPI_DOUBLE, isrc, &
                          mpi_tag_mesg+1, p_comm_glb, p_err)
            deallocate(sbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE scatter_concat_2d

!-----------------------------------------------------------------------------

   SUBROUTINE scatter_concat_3d(grid_concat, mdata, block_data)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      real(r8), intent(in) :: mdata(:,:,:)
      type(block_data_real8_3d), intent(inout) :: block_data

      integer :: iblk, jblk, ixseg, iyseg, idata, idim1
      integer :: ndim1, xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(4), smesg(4), isrc
      real(r8), allocatable :: sbuf(:,:,:), rbuf(:,:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  ndim1 = size(block_data%blk(iblk, jblk)%val, 1)
                  smesg = (/p_iam_glb, ixseg, iyseg, ndim1/)
                  CALL mpi_send(smesg, 4, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+1, p_comm_glb, p_err)
                  allocate(rbuf(ndim1, xcnt, ycnt))
                  CALL mpi_recv(rbuf, ndim1*xcnt*ycnt, MPI_DOUBLE, &
                                p_address_master, mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
                  block_data%blk(iblk, jblk)%val(:, xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt) = rbuf
                  deallocate(rbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 4, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            ndim1 = rmesg(4)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(sbuf(ndim1, xcnt, ycnt))
            DO idim1 = 1, ndim1
               sbuf(idim1,:,:) = mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt, idim1)
            ENDDO
            CALL mpi_send(sbuf, ndim1*xcnt*ycnt, MPI_DOUBLE, isrc, &
                          mpi_tag_mesg+1, p_comm_glb, p_err)
            deallocate(sbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE scatter_concat_3d

!-----------------------------------------------------------------------------

   SUBROUTINE scatter_concat_4d(grid_concat, mdata, block_data)

      USE MOD_SPMD_Task
      IMPLICIT NONE

      type(grid_concat_type), intent(in) :: grid_concat
      real(r8), intent(in) :: mdata(:,:,:,:)
      type(block_data_real8_4d), intent(inout) :: block_data

      integer :: iblk, jblk, ixseg, iyseg, idata, idim1, idim2
      integer :: ndim1, ndim2, xbdsp, ybdsp, xgdsp, ygdsp, xcnt, ycnt
      integer :: rmesg(5), smesg(5), isrc
      real(r8), allocatable :: sbuf(:,:,:,:), rbuf(:,:,:,:)

      IF (p_is_io) THEN
         DO iyseg = 1, grid_concat%nyseg
            DO ixseg = 1, grid_concat%nxseg
               iblk = grid_concat%xsegs(ixseg)%blk
               jblk = grid_concat%ysegs(iyseg)%blk
               IF (gblock%pio(iblk, jblk) == p_iam_glb) THEN
                  xbdsp = grid_concat%xsegs(ixseg)%bdsp
                  ybdsp = grid_concat%ysegs(iyseg)%bdsp
                  xcnt = grid_concat%xsegs(ixseg)%cnt
                  ycnt = grid_concat%ysegs(iyseg)%cnt
                  ndim1 = size(block_data%blk(iblk, jblk)%val, 1)
                  ndim2 = size(block_data%blk(iblk, jblk)%val, 2)
                  smesg = (/p_iam_glb, ixseg, iyseg, ndim1, ndim2/)
                  CALL mpi_send(smesg, 5, MPI_INTEGER, p_address_master, &
                                mpi_tag_mesg+1, p_comm_glb, p_err)
                  allocate(rbuf(ndim1, ndim2, xcnt, ycnt))
                  CALL mpi_recv(rbuf, ndim1*ndim2*xcnt*ycnt, MPI_DOUBLE, &
                                p_address_master, mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
                  block_data%blk(iblk, jblk)%val(:, :, xbdsp+1:xbdsp+xcnt, ybdsp+1:ybdsp+ycnt) = rbuf
                  deallocate(rbuf)
               END IF
            END DO
         END DO
      END IF

      IF (p_is_master) THEN
         DO idata = 1, grid_concat%ndatablk
            CALL mpi_recv(rmesg, 5, MPI_INTEGER, MPI_ANY_SOURCE, &
                          mpi_tag_mesg+1, p_comm_glb, p_stat, p_err)
            isrc  = rmesg(1)
            ixseg = rmesg(2)
            iyseg = rmesg(3)
            ndim1 = rmesg(4)
            ndim2 = rmesg(5)
            xgdsp = grid_concat%xsegs(ixseg)%gdsp
            ygdsp = grid_concat%ysegs(iyseg)%gdsp
            xcnt = grid_concat%xsegs(ixseg)%cnt
            ycnt = grid_concat%ysegs(iyseg)%cnt
            allocate(sbuf(ndim1, ndim2, xcnt, ycnt))
            DO idim2 = 1, ndim2
               DO idim1 = 1, ndim1
                  sbuf(idim1,idim2,:,:) = mdata(xgdsp+1:xgdsp+xcnt, ygdsp+1:ygdsp+ycnt, idim1, idim2)
               ENDDO
            ENDDO
            CALL mpi_send(sbuf, ndim1*ndim2*xcnt*ycnt, MPI_DOUBLE, isrc, &
                          mpi_tag_mesg+1, p_comm_glb, p_err)
            deallocate(sbuf)
         END DO
      END IF
      CALL mpi_barrier(p_comm_glb, p_err)

   END SUBROUTINE scatter_concat_4d

#endif

END MODULE MOD_GridConcat
