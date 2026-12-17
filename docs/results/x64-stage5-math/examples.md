# Formal derivations

From [Metamath set.mm](https://github.com/metamath/set.mm/tree/27abc3a4bf1fb61d403cba8203397d6b64a5801a), CC0. Formatting added by the exporter. The formulas retain the original ASCII notation. A numbered step names an inference rule and its premises. A given named step followed by a number comes from an earlier part of the source proof.

## 2p2e4 · complete

[Original proof](https://github.com/metamath/set.mm/blob/27abc3a4bf1fb61d403cba8203397d6b64a5801a/set.mm#L121548)

```text
Theorem 2p2e4
Claim |- ( 2 + 2 ) = 4
Proof
1. df-2  |- 2 = ( 1 + 1 )
2. oveq2i (1)  |- ( 2 + 2 ) = ( 2 + ( 1 + 1 ) )
3. df-4  |- 4 = ( 3 + 1 )
4. df-3  |- 3 = ( 2 + 1 )
5. oveq1i (4)  |- ( 3 + 1 ) = ( ( 2 + 1 ) + 1 )
6. 2cn  |- 2 e. CC
7. ax-1cn  |- 1 e. CC
8. ax-1cn  |- 1 e. CC
9. addassi (6, 7, 8)  |- ( ( 2 + 1 ) + 1 ) = ( 2 + ( 1 + 1 ) )
10. 3eqtri (3, 5, 9)  |- 4 = ( 2 + ( 1 + 1 ) )
11. eqtr4i (2, 10)  |- ( 2 + 2 ) = 4
```

## addcom · conditional excerpt

[Original proof](https://github.com/metamath/set.mm/blob/27abc3a4bf1fb61d403cba8203397d6b64a5801a/set.mm#L113857)

```text
Derivation from addcom
class A B
Given step3  |- ( ( A e. CC /\ B e. CC ) -> A e. CC )
Given step4  |- ( ( A e. CC /\ B e. CC ) -> B e. CC )
Given step6  |- ( ( A e. CC /\ B e. CC ) -> ( A + B ) e. CC )
Given step13  |- ( ( A e. CC /\ B e. CC ) -> ( A + A ) e. CC )
Given step16  |- ( ( A e. CC /\ B e. CC ) -> ( ( ( A + A ) + B ) + B ) = ( ( ( A + B ) + A ) + B ) )
Claim |- ( ( A e. CC /\ B e. CC ) -> ( A + B ) = ( B + A ) )
Proof
1. addcld (step13, step4)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + A ) + B ) e. CC )
2. addcld (step6, step3)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + B ) + A ) e. CC )
3. addcan2  |- ( ( ( ( A + A ) + B ) e. CC /\ ( ( A + B ) + A ) e. CC /\ B e. CC ) -> ( ( ( ( A + A ) + B ) + B ) = ( ( ( A + B ) + A ) + B ) <-> ( ( A + A ) + B ) = ( ( A + B ) + A ) ) )
4. syl3anc (1, 2, step4, 3)  |- ( ( A e. CC /\ B e. CC ) -> ( ( ( ( A + A ) + B ) + B ) = ( ( ( A + B ) + A ) + B ) <-> ( ( A + A ) + B ) = ( ( A + B ) + A ) ) )
5. mpbid (step16, 4)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + A ) + B ) = ( ( A + B ) + A ) )
6. addassd (step3, step3, step4)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + A ) + B ) = ( A + ( A + B ) ) )
7. addassd (step3, step4, step3)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + B ) + A ) = ( A + ( B + A ) ) )
8. 3eqtr3d (5, 6, 7)  |- ( ( A e. CC /\ B e. CC ) -> ( A + ( A + B ) ) = ( A + ( B + A ) ) )
9. addcld (step4, step3)  |- ( ( A e. CC /\ B e. CC ) -> ( B + A ) e. CC )
10. addcan  |- ( ( A e. CC /\ ( A + B ) e. CC /\ ( B + A ) e. CC ) -> ( ( A + ( A + B ) ) = ( A + ( B + A ) ) <-> ( A + B ) = ( B + A ) ) )
11. syl3anc (step3, step6, 9, 10)  |- ( ( A e. CC /\ B e. CC ) -> ( ( A + ( A + B ) ) = ( A + ( B + A ) ) <-> ( A + B ) = ( B + A ) ) )
12. mpbid (8, 11)  |- ( ( A e. CC /\ B e. CC ) -> ( A + B ) = ( B + A ) )
```

## sqrt2irr · conditional excerpt

[Original proof](https://github.com/metamath/set.mm/blob/27abc3a4bf1fb61d403cba8203397d6b64a5801a/set.mm#L171798)

```text
Derivation from sqrt2irr
setvar x y z n
Distinct n x, n y, n z, x y, x z, y z
Given step78  |- ( y e. NN -> A. z e. NN ( z < ( y + 1 ) -> A. x e. ZZ ( sqrt ` 2 ) =/= ( x / z ) ) )
Given step79  |- ( y e. NN -> y < ( y + 1 ) )
Given step80  |- ( z = y -> ( z < ( y + 1 ) <-> y < ( y + 1 ) ) )
Given step82  |- ( z = y -> ( ( sqrt ` 2 ) =/= ( x / z ) <-> -. ( sqrt ` 2 ) = ( x / y ) ) )
Claim |- ( sqrt ` 2 ) e/ QQ
Proof
1. ralbidv (step82)  |- ( z = y -> ( A. x e. ZZ ( sqrt ` 2 ) =/= ( x / z ) <-> A. x e. ZZ -. ( sqrt ` 2 ) = ( x / y ) ) )
2. ralnex  |- ( A. x e. ZZ -. ( sqrt ` 2 ) = ( x / y ) <-> -. E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) )
3. syl6bb (1, 2)  |- ( z = y -> ( A. x e. ZZ ( sqrt ` 2 ) =/= ( x / z ) <-> -. E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) ) )
4. imbi12d (step80, 3)  |- ( z = y -> ( ( z < ( y + 1 ) -> A. x e. ZZ ( sqrt ` 2 ) =/= ( x / z ) ) <-> ( y < ( y + 1 ) -> -. E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) ) ) )
5. rspcv (4)  |- ( y e. NN -> ( A. z e. NN ( z < ( y + 1 ) -> A. x e. ZZ ( sqrt ` 2 ) =/= ( x / z ) ) -> ( y < ( y + 1 ) -> -. E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) ) ) )
6. mp2d (step78, step79, 5)  |- ( y e. NN -> -. E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) )
7. nrex (6)  |- -. E. y e. NN E. x e. ZZ ( sqrt ` 2 ) = ( x / y )
8. elq  |- ( ( sqrt ` 2 ) e. QQ <-> E. x e. ZZ E. y e. NN ( sqrt ` 2 ) = ( x / y ) )
9. rexcom  |- ( E. x e. ZZ E. y e. NN ( sqrt ` 2 ) = ( x / y ) <-> E. y e. NN E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) )
10. bitri (8, 9)  |- ( ( sqrt ` 2 ) e. QQ <-> E. y e. NN E. x e. ZZ ( sqrt ` 2 ) = ( x / y ) )
11. mtbir (7, 10)  |- -. ( sqrt ` 2 ) e. QQ
12. nelir (11)  |- ( sqrt ` 2 ) e/ QQ
```

## binom · conditional excerpt

[Original proof](https://github.com/metamath/set.mm/blob/27abc3a4bf1fb61d403cba8203397d6b64a5801a/set.mm#L163414)

```text
Derivation from binom
setvar k x n
class A B N
Distinct A k, B k, N k, A n, A x, B n, B x, N x, k n, k x, n x
Given step80  |- ( N e. NN0 -> ( ( A e. CC /\ B e. CC ) -> ( ( A + B ) ^ N ) = sum_ k e. ( 0 ... N ) ( ( N _C k ) x. ( ( A ^ ( N - k ) ) x. ( B ^ k ) ) ) ) )
Claim |- ( ( A e. CC /\ B e. CC /\ N e. NN0 ) -> ( ( A + B ) ^ N ) = sum_ k e. ( 0 ... N ) ( ( N _C k ) x. ( ( A ^ ( N - k ) ) x. ( B ^ k ) ) ) )
Proof
1. impcom (step80)  |- ( ( ( A e. CC /\ B e. CC ) /\ N e. NN0 ) -> ( ( A + B ) ^ N ) = sum_ k e. ( 0 ... N ) ( ( N _C k ) x. ( ( A ^ ( N - k ) ) x. ( B ^ k ) ) ) )
2. 3impa (1)  |- ( ( A e. CC /\ B e. CC /\ N e. NN0 ) -> ( ( A + B ) ^ N ) = sum_ k e. ( 0 ... N ) ( ( N _C k ) x. ( ( A ^ ( N - k ) ) x. ( B ^ k ) ) ) )
```

## pythag · conditional excerpt

[Original proof](https://github.com/metamath/set.mm/blob/27abc3a4bf1fb61d403cba8203397d6b64a5801a/set.mm#L353505)

```text
Derivation from pythag
setvar x y
class A B C F O X Y Z
Distinct A x, A y, B x, B y, C x, C y, x y
Given step2  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( Z ^ 2 ) = ( ( ( X ^ 2 ) + ( Y ^ 2 ) ) - ( 2 x. ( ( X x. Y ) x. ( cos ` O ) ) ) ) )
Given step19  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> X e. CC )
Given step25  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> Y e. CC )
Given step32  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( ( ( X ^ 2 ) + ( Y ^ 2 ) ) - ( 2 x. ( ( X x. Y ) x. ( cos ` O ) ) ) ) = ( ( ( X ^ 2 ) + ( Y ^ 2 ) ) - 0 ) )
Claim |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( Z ^ 2 ) = ( ( X ^ 2 ) + ( Y ^ 2 ) ) )
Proof
1. sqcld (step19)  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( X ^ 2 ) e. CC )
2. sqcld (step25)  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( Y ^ 2 ) e. CC )
3. addcld (1, 2)  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( ( X ^ 2 ) + ( Y ^ 2 ) ) e. CC )
4. subid1d (3)  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( ( ( X ^ 2 ) + ( Y ^ 2 ) ) - 0 ) = ( ( X ^ 2 ) + ( Y ^ 2 ) ) )
5. 3eqtrd (step2, step32, 4)  |- ( ( ( A e. CC /\ B e. CC /\ C e. CC ) /\ ( A =/= C /\ B =/= C ) /\ O e. { ( _pi / 2 ) , -u ( _pi / 2 ) } ) -> ( Z ^ 2 ) = ( ( X ^ 2 ) + ( Y ^ 2 ) ) )
```

