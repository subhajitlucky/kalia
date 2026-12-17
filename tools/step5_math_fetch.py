"""Fetch the pinned CC0 source and Ubuntu amd64 verifier, without installation."""
import subprocess
from tools.step5_fetch import fetch
from tools.step5_math import SRC, ARCHIVE, REV, CHECKER, check, sha

DEB = "metamath_0.195-1_amd64.deb"
DEB_HASH = "39eade4918aa78bda43e6aa312505810c915a1aaa4dc49dda31d72d001bcaa91"


def main():
    fetch(SRC/"corpus.tar.gz",f"https://codeload.github.com/metamath/set.mm/tar.gz/{REV}",ARCHIVE)
    fetch(SRC/DEB,"https://archive.ubuntu.com/ubuntu/pool/universe/m/metamath/"+DEB,DEB_HASH)
    binary = SRC/"verifier/usr/bin/metamath"
    if not binary.exists():
        subprocess.run(["dpkg-deb","-x",str(SRC/DEB),str(SRC/"verifier")],check=True)
    check(sha(binary)==CHECKER,"unexpected verifier binary")


if __name__=="__main__":
    main()
