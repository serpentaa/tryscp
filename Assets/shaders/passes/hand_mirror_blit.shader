// hand_mirror_blit: a standalone module, the whole shader for Borealis.Vulkan (docs/reference/borealis-standalone-modules.md).
// HEADER: Description = "Additive blit for Hand Mirror Photon Splat";

#include "sbox/pass.slangh"

Mode( Default );
Mode( Forward );
#include "common/features.hlsl"

#include "common/shared.hlsl"

struct VertexInput
{
	#include "common/vertexinput.hlsl"
};

struct PixelInput
{
	#include "common/pixelinput.hlsl"
};

#if ( PROGRAM == VFX_PROGRAM_VS )
#include "common/vertex.hlsl"

[shader( "vertex" )] PixelInput MainVs( VertexInput v )
{
	PixelInput i = ProcessVertex( v );
	return FinalizeVertex( i );
}

#endif // VS

#if ( PROGRAM == VFX_PROGRAM_PS )
#include "common/pixel.hlsl"

RenderState( BlendEnable, true );
RenderState( SrcBlend, ONE );
RenderState( DstBlend, ONE );
RenderState( BlendOp, ADD );
RenderState( DepthEnable, false );
RenderState( DepthWriteEnable, false );

SamplerState g_sSplatSampler < Filter( BILINEAR ); AddressU( CLAMP ); AddressV( CLAMP ); >;
Texture2D g_tPhotonSplat < Attribute( "PhotonSplat" ); SrgbRead( false ); >;

[shader( "pixel" )] float4 MainPs( PixelInput i ) : SV_Target0
{
	float2 uv = i.vPositionSs.xy * g_vInvViewportSize;
	float4 splat = g_tPhotonSplat.Sample( g_sSplatSampler, uv );
	return float4( splat.rgb, 1.0 );
}

#endif // PS

