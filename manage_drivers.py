"""등록된 운전자 관리
  python manage_drivers.py list
  python manage_drivers.py info 이름
  python manage_drivers.py rename 옛이름 새이름
  python manage_drivers.py delete 이름 [--delete-history] [--yes]
얼굴 사진은 이 컴퓨터의 데이터베이스 파일에만 저장되며, delete 로 완전히 지울 수 있다."""
import argparse
import sys

from config import DB_PATH
from database import EventDB


def cmd_list(db, args):
    drivers = db.list_drivers()
    if not drivers:
        print("등록된 운전자가 없습니다. (python enroll.py --name 이름)")
        return 0
    print(f"{'ID':<4}{'이름':<14}{'등록일':<22}{'얼굴 샘플':<10}눈 구분 품질 d'")
    for did, name, created, n_faces, quality in drivers:
        print(f"{did:<4}{name:<14}{created:<22}{n_faces:<10}{quality:.2f}" if quality is not None
              else f"{did:<4}{name:<14}{created:<22}{n_faces:<10}-")
    return 0


def cmd_info(db, args):
    driver_id = db.find_driver(args.name)
    if driver_id is None:
        print(f"'{args.name}' 운전자가 없습니다.")
        return 1
    info = db.driver_info(driver_id)
    print(f"이름: {info['name']} (id={driver_id})\n등록일: {info['created_at']}\n얼굴 샘플: {info['face_samples']}장")
    if info["feature"] is not None:
        print(f"눈 측정 방법: {info['feature']}  기준값: {info['threshold']:.3f}  품질 d'={info['quality']:.2f}")
    ear = db.get_ear_profile(driver_id)
    if ear is not None:
        print(f"EAR 기준값: {ear['threshold']:.3f}  (뜸 {ear['open_mean']:.3f} / 감김 {ear['closed_mean']:.3f})  품질 d'={ear['quality']:.2f}")
    print(f"주행 세션 수: {info['sessions']}")
    return 0


def cmd_rename(db, args):
    try:
        ok = db.rename_driver(args.old, args.new)
    except ValueError as e:
        print(e)
        return 1
    print(f"이름을 바꿨습니다: {args.old} -> {args.new}" if ok else f"'{args.old}' 운전자가 없습니다.")
    return 0 if ok else 1


def cmd_delete(db, args):
    driver_id = db.find_driver(args.name)
    if driver_id is None:
        print(f"'{args.name}' 운전자가 없습니다.")
        return 1
    info = db.driver_info(driver_id)
    scope = "얼굴 사진, 눈 기준값, 그리고 주행/졸음 기록까지" if args.delete_history else "얼굴 사진과 눈 기준값 (주행 기록은 Guest로 남음)"
    print(f"삭제 대상: {args.name} - 얼굴 샘플 {info['face_samples']}장, 세션 {info['sessions']}개")
    print(f"삭제 범위: {scope}. 되돌릴 수 없습니다.")
    if not args.yes and input("정말 삭제할까요? (yes/no): ").strip().lower() != "yes":
        print("취소했습니다.")
        return 1
    db.delete_driver(driver_id, delete_history=args.delete_history)
    print("삭제했습니다.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="등록된 운전자 관리")
    parser.add_argument("--db", default=DB_PATH, help="데이터베이스 파일")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="운전자 목록")
    p = sub.add_parser("info", help="운전자 상세 정보"); p.add_argument("name")
    p = sub.add_parser("rename", help="이름 바꾸기"); p.add_argument("old"); p.add_argument("new")
    p = sub.add_parser("delete", help="운전자 삭제"); p.add_argument("name")
    p.add_argument("--delete-history", action="store_true", help="주행/졸음 기록도 함께 삭제")
    p.add_argument("--yes", action="store_true", help="확인 질문 없이 삭제")
    args = parser.parse_args(argv)
    db = EventDB(args.db)
    try:
        return {"list": cmd_list, "info": cmd_info, "rename": cmd_rename, "delete": cmd_delete}[args.cmd](db, args)
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
