using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbox;

/// <summary>
/// Автоматически строит BVH геометрии уровня из статических коллайдеров сцены (BoxCollider, PlaneCollider,
/// ModelCollider) с использованием публичного API sbox.
/// </summary>
[Title( "Hand Mirror BVH Builder" )]
[Category( "Rendering" )]
public sealed class HandMirrorBvhBuilder : Component
{
	[Property, Title( "Автосборка при старте" )]
	public bool BuildOnStart { get; set; } = true;

	[Property, Title( "Исключить объекты с тегом" )]
	public string IgnoreTag { get; set; } = "mirror_ignore";

	private MapInstance _mapInstance;

	protected override void OnStart()
	{
		_mapInstance = Scene?.GetAllComponents<MapInstance>().FirstOrDefault();
		if ( _mapInstance is not null )
		{
			_mapInstance.OnMapLoaded += RebuildSceneBvh;
		}

		if ( BuildOnStart )
		{
			RebuildSceneBvh();
		}
	}

	protected override void OnDestroy()
	{
		if ( _mapInstance is not null && _mapInstance.IsValid() )
		{
			_mapInstance.OnMapLoaded -= RebuildSceneBvh;
		}
	}

	/// <summary>
	/// Собирает треугольники со всех статических коллайдеров сцены и строит BVH.
	/// </summary>
	public void RebuildSceneBvh()
	{
		var mapper = Components.Get<HandMirrorPhotonMapper>()
			?? Scene?.GetAllComponents<HandMirrorPhotonMapper>().FirstOrDefault();

		if ( mapper is null )
			return;

		var worldTriangles = new List<Vector3>( 16384 );

		// 1. Все BoxCollider в сцене (стены, блоки, ящики, пол из кубов)
		foreach ( var box in Scene.GetAllComponents<BoxCollider>() )
		{
			if ( !box.IsValid() || !box.Active || !box.Static )
				continue;

			if ( ShouldSkipObject( box.GameObject, mapper.GameObject ) )
				continue;

			AppendBoxTriangles( box.Center, box.Scale, box.WorldTransform, worldTriangles );
		}

		// 2. Все PlaneCollider (плоский пол сцены)
		foreach ( var plane in Scene.GetAllComponents<PlaneCollider>() )
		{
			if ( !plane.IsValid() || !plane.Active || !plane.Static )
				continue;

			if ( ShouldSkipObject( plane.GameObject, mapper.GameObject ) )
				continue;

			var half = plane.Scale * 50.0f;
			AppendBoxTriangles( plane.Center, new Vector3( half.x * 2.0f, half.y * 2.0f, 1.0f ), plane.WorldTransform, worldTriangles );
		}

		// 3. Все ModelCollider (аппроксимация по границам модели коллайдера)
		foreach ( var modelCol in Scene.GetAllComponents<ModelCollider>() )
		{
			if ( !modelCol.IsValid() || !modelCol.Active || !modelCol.Static )
				continue;

			if ( ShouldSkipObject( modelCol.GameObject, mapper.GameObject ) )
				continue;

			if ( modelCol.Model is not null && modelCol.Model.IsValid )
			{
				var bounds = modelCol.Model.Bounds;
				AppendBoxTriangles( bounds.Center, bounds.Size, modelCol.WorldTransform, worldTriangles );
			}
		}

		mapper.BuildLevelBvh( worldTriangles.ToArray() );
	}

	private bool ShouldSkipObject( GameObject go, GameObject mirrorRoot )
	{
		if ( go == mirrorRoot || go.IsDescendant( mirrorRoot ) )
			return true;

		if ( go.Tags.Has( "reflection" ) )
			return true;

		if ( !string.IsNullOrEmpty( IgnoreTag ) && go.Tags.Has( IgnoreTag ) )
			return true;

		return false;
	}

	private static void AppendBoxTriangles( Vector3 localCenter, Vector3 localSize, Transform worldTransform, List<Vector3> output )
	{
		var h = localSize * 0.5f;
		var c = localCenter;

		var v000 = worldTransform.PointToWorld( c + new Vector3( -h.x, -h.y, -h.z ) );
		var v100 = worldTransform.PointToWorld( c + new Vector3( +h.x, -h.y, -h.z ) );
		var v110 = worldTransform.PointToWorld( c + new Vector3( +h.x, +h.y, -h.z ) );
		var v010 = worldTransform.PointToWorld( c + new Vector3( -h.x, +h.y, -h.z ) );

		var v001 = worldTransform.PointToWorld( c + new Vector3( -h.x, -h.y, +h.z ) );
		var v101 = worldTransform.PointToWorld( c + new Vector3( +h.x, -h.y, +h.z ) );
		var v111 = worldTransform.PointToWorld( c + new Vector3( +h.x, +h.y, +h.z ) );
		var v011 = worldTransform.PointToWorld( c + new Vector3( -h.x, +h.y, +h.z ) );

		AddQuad( output, v001, v101, v111, v011 );
		AddQuad( output, v010, v110, v100, v000 );
		AddQuad( output, v100, v110, v111, v101 );
		AddQuad( output, v010, v000, v001, v011 );
		AddQuad( output, v110, v010, v011, v111 );
		AddQuad( output, v000, v100, v101, v001 );
	}

	private static void AddQuad( List<Vector3> output, Vector3 a, Vector3 b, Vector3 c, Vector3 d )
	{
		output.Add( a );
		output.Add( b );
		output.Add( c );

		output.Add( a );
		output.Add( c );
		output.Add( d );
	}
}
